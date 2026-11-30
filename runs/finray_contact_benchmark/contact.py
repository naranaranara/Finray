"""Score geometrical contact and material relative velocity on frozen rollouts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PRIOR = RUNS / "finray_surface_cadence"
sys.path.insert(0, str(PRIOR))
from score import DATA, closest_points_on_triangles, read, score, write

PROTOCOL_SHA256 = "84c94ba80d47b801c91115b31a01602cc5a6ab835d69ee7b01a8d6d1e74b12b1"
WEIGHTED_FIELDS = {
    "gap_abs": "near_area", "normal_abs": "near_area", "tangent_abs": "near_area",
    "contact_normal_abs": "fem_area", "contact_tangent_abs": "fem_area",
}


def protocol():
    path = OUT / "protocol.json"
    assert sha256(path.read_bytes()).hexdigest() == PROTOCOL_SHA256
    return read(path)


def query(triangles, center, radius, search_gap, scope=None):
    relative = triangles - center
    lo = relative.min(1)
    hi = relative.max(1)
    distance = np.linalg.norm(np.maximum(np.maximum(lo, -hi), 0.), axis=1)
    selected = distance <= radius + search_gap + 1e-12
    if scope is not None:
        selected |= scope
    ids = np.flatnonzero(selected)
    gap = np.full(len(triangles), np.inf)
    closest = np.zeros((len(triangles), 3))
    if len(ids):
        gap[ids], closest[ids] = closest_points_on_triangles(center, triangles[ids])
        gap[ids] -= radius
    return gap, closest


def barycentric(triangles, points):
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    n2 = np.einsum("ij,ij->i", n, n)
    assert (n2 > 0).all()
    t = np.einsum("ij,ij->i", np.cross(points - a, v), n) / n2
    s = np.einsum("ij,ij->i", np.cross(u, points - a), n) / n2
    result = np.column_stack((1. - t - s, t, s))
    assert ((result >= -1e-8) & (result <= 1. + 1e-8)).all()
    return result


def relative_displacement(current, previous, faces, weights, sphere_local):
    current_q, center, rotation = current
    previous_q, old_center, old_rotation = previous
    finger = np.einsum("ij,ijk->ik", weights, current_q[faces] - previous_q[faces])
    sphere = center - old_center + sphere_local @ (rotation - old_rotation).T
    return sphere - finger


class Trajectories:
    def __init__(self, cid, folder):
        data = DATA / "cases" / cid
        self.predicted = np.load(folder / "positions.npy", mmap_mode="r")
        self.relative_rotations = np.load(folder / "rotations.npy", mmap_mode="r")
        assert len(self.predicted) == len(self.relative_rotations) == 650
        self.original = [np.load(data / f"{side}_position_m.npy", mmap_mode="r")
                         for side in ("left", "right")]
        self.poses = np.load(data / "sphere_pose_xyz_xyzw.npy", mmap_mode="r")
        self.rotations = Rotation.from_quat(self.poses[:, 3:]).as_matrix()
        self.controls = np.load(data / "controls.npy", mmap_mode="r")
        with np.load(data / "geometry.npz") as g:
            self.surface = [g[f"{side}_surface_indices"] for side in ("left", "right")]
            self.sphere = g["body_id"] == 2
            assert not self.sphere[:sum(map(len, self.surface))].any()
            self.rest = g["X"].astype(np.float32).astype(np.float64)
            self.offset = self.rest[self.sphere].mean(0) - g["sphere_initial_center_m"]
            self.initial_rotation = g["sphere_initial_rotation"]
            self.faces = g["faces"][~self.sphere[g["faces"]].any(1)]
            self.side = g["body_id"][self.faces[:, 0]]
            self.fixed = g["fixed_mask"]
            self.body = g["body_id"]
        rest_triangles = self.rest[self.faces]
        a, b, c = rest_triangles.transpose(1, 0, 2)
        self.area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        assert (self.area > 0).all()
        nodes, axes = np.nonzero(self.fixed)
        q_fixed = (self.rest[nodes, axes].astype(np.float32) +
                   self.controls[:, 9:15].astype(np.float32)[:, self.body[nodes] * 3 + axes])
        assert np.array_equal(self.predicted[:, nodes, axes], q_fixed)
        assert np.isfinite(self.predicted).all() and np.isfinite(self.relative_rotations).all()

    def fem(self, frame):
        x = self.rest.copy()
        x[~self.sphere] = np.concatenate([a[frame, ids] for a, ids in zip(self.original, self.surface)])
        return x, self.poses[frame, :3], self.rotations[frame]

    def prediction(self, frame):
        q = self.predicted[frame - 1].astype(np.float64)
        relative = self.relative_rotations[frame - 1]
        center = q[self.sphere].mean(0) - relative @ self.offset
        return q, center, relative @ self.initial_rotation


def contact_rows(t, settings):
    near_gap = settings["geometry"]["fem_near_contact_gap_m"]
    active_gap = settings["geometry"]["geometry_contact_gap_m"]
    dt = settings["native_step_s"]
    previous_fem = previous_prediction = t.fem(0)
    for index in range(1, settings["steps"] + 1):
        fem = t.fem(index)
        prediction = t.prediction(index)
        radius = t.controls[index - 1, 18]
        fem_triangles = fem[0][t.faces]
        fem_gap, points = query(fem_triangles, fem[1], radius, near_gap)
        active = fem_gap <= active_gap
        near = fem_gap <= near_gap
        pred_gap, _ = query(prediction[0][t.faces], prediction[1], radius, active_gap, near)
        pred_active = pred_gap <= active_gap
        area = t.area[near]
        normal = fem[1] - points[near]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        sphere_local = (-radius * normal) @ fem[2]
        weights = barycentric(fem_triangles[near], points[near])
        faces = t.faces[near]
        error = (relative_displacement(prediction, previous_prediction, faces, weights, sphere_local) -
                 relative_displacement(fem, previous_fem, faces, weights, sphere_local)) / dt
        normal_error = np.einsum("ij,ij->i", error, normal)
        tangent = np.linalg.norm(error - normal_error[:, None] * normal, axis=1)
        contact = active[near]
        yield dict(
            frame=index, near_area=float(area.sum()), fem_area=float(t.area[active].sum()),
            pred_area=float(t.area[pred_active].sum()),
            patch_intersection=float(t.area[active & pred_active].sum()),
            patch_union=float(t.area[active | pred_active].sum()),
            gap_abs=float(area @ np.abs(pred_gap[near] - fem_gap[near])),
            normal_abs=float(area @ np.abs(normal_error)), tangent_abs=float(area @ tangent),
            contact_normal_abs=float(area[contact] @ np.abs(normal_error[contact])),
            contact_tangent_abs=float(area[contact] @ tangent[contact]),
            floor_gap_abs=float(abs(prediction[1][0] - fem[1][0])),
            fem_touch=[bool((active & (t.side == i)).any()) for i in range(2)],
            pred_touch=[bool((pred_active & (t.side == i)).any()) for i in range(2)],
        )
        previous_fem, previous_prediction = fem, prediction


def sums(rows):
    fields = tuple(WEIGHTED_FIELDS) + (
        "near_area", "fem_area", "pred_area", "patch_intersection", "patch_union", "floor_gap_abs",
    )
    return dict(frames=len(rows), **{field: sum(r[field] for r in rows) for field in fields})


def endpoints(rows, key):
    events = []
    for side in range(2):
        onset = next((r["frame"] for r in rows if r[key][side]), None)
        release = next((r["frame"] for r in rows if onset and r["frame"] > onset and not r[key][side]), None)
        events.append(dict(onset=onset, separation=release))
    return events


def arm_source(arm, cid, settings):
    if arm == "train14":
        folder = OUT / arm / cid
        best = read(RUNS / "finray_sofa_pgr_baseline14" / "checkpoint_selection.json")["TRAIN14"]["best"]
        digest = best["checkpoint_sha256"]
    else:
        folder = PRIOR / "surface" / arm / cid
        training = read(RUNS / "finray_pgr_rollout_refiner_pilot" / "training_result.json")
        digest = training[arm]["base_checkpoint_sha256"]
    path = folder / "rollout.json"
    deadline = perf_counter() + 1800
    while not path.exists() or (arm == "train14" and not path.read_bytes().endswith(b"\n")):
        if perf_counter() >= deadline:
            raise TimeoutError(path)
        sleep(2)
    meta = read(path)
    assert meta["checkpoint_sha256"] == digest and meta["numeric_rescues"] == 0
    assert meta["saved"] == meta["advanced"] == settings["steps"] and meta["frame_step"] == 1
    return folder, meta


def run(arm):
    settings = protocol()
    for cid in settings["cases"]:
        begin = perf_counter()
        folder, meta = arm_source(arm, cid, settings)
        output = OUT / "scores" / arm / cid
        output.mkdir(parents=True, exist_ok=True)
        if (output / "contact.json").exists():
            continue
        strict_path = output / "strict.json" if arm == "train14" else folder / "score.json"
        if not strict_path.exists() and arm == "train14":
            write(strict_path, score(folder, cid, meta))
        strict = read(strict_path)
        rows = list(contact_rows(Trajectories(cid, folder), settings))
        first_inversion = strict["score"]["first_volume_inversion"]
        cutoff = len(rows) if first_inversion is None else first_inversion - 1
        assert len(rows) == strict["score"]["count"] == settings["steps"]
        # The independent area and previous nearest-point classifiers must agree on all sides.
        for row, check in zip(rows, strict["rows"]):
            assert row["frame"] == check["frame"]
            assert all(actual == (c["gap_m"] <= settings["geometry"]["geometry_contact_gap_m"])
                       for actual, c in zip(row["pred_touch"], check["contacts"]))
        write(output / "contact.json", dict(
            rows=rows, sums=sums(rows), before_first_inversion=sums(rows[:cutoff]),
            at_or_after_first_inversion=sums(rows[cutoff:]),
            fem_events=endpoints(rows, "fem_touch"), predicted_events=endpoints(rows, "pred_touch"),
            protocol_sha256=PROTOCOL_SHA256, strict_audit=str(strict_path.relative_to(RUNS)),
        ))
        print(arm, cid, round(perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("train14", "A", "B"))
    with threadpool_limits(limits=1):
        run(parser.parse_args().arm)
