"""Refine two adjacent, independent mesh predictions using point contacts."""
import numpy as np
from scipy.spatial.transform import Rotation

from pgr.contact.cup import balance_z, contacts, object_forces
from pgr.data.protocol import read


class Finger:
    def __init__(self, j, geometry, triangles, table):
        side = ("left", "right")[j]
        ids = geometry[f"{side}_surface_indices"]
        self.faces = np.searchsorted(ids, triangles)
        if not np.array_equal(ids[self.faces], triangles):
            raise ValueError("Cup contact faces must index the finger surface")
        self.indices = np.flatnonzero(geometry["body_id"] == j)
        self.G, self.sag, self.obs, self.settling = table
        self.mapping = np.full(len(self.indices), -1)
        self.mapping[self.obs] = np.arange(len(self.obs))
        fixed = geometry["fixed_mask"][self.indices].all(1)
        offset = geometry["X"][self.indices][fixed] - self.sag[fixed]
        if not len(offset) or not np.allclose(offset, offset.mean(0), rtol=0, atol=1e-7):
            raise ValueError("Finger clamp differs from the reference translation")
        self.offset = offset.mean(0)
        self.columns = {}

    def shape(self, free, nodes, loads):
        active = np.flatnonzero(np.linalg.norm(loads, axis=1) > 1e-14)
        if not len(active):
            return free
        result = free.copy()
        displacement = np.zeros((len(self.obs), 3))
        for i in active:
            node = int(nodes[i])
            if node not in self.columns:
                self.columns[node] = self.G[:, 3*node:3*node+3].copy().reshape(-1, 3, 3)
            displacement += np.einsum("nij,j->ni", self.columns[node], loads[i])
        result[self.obs] += displacement
        return result


def point_tables(tables, settling_path):
    """Keep the original double-precision reference surfaces for the final point layer."""
    with np.load(settling_path) as history:
        rest = history["rest_m"].reshape(2, -1, 3)
        delta = history["displacement_m"]
    return [(t["point_G"], t["point_sag"], t["obs_local"].cpu().numpy(), rest[j] + delta[:, j])
            for j, t in enumerate(tables)]


class CupDecoder:
    def __init__(self, case, geometry, meta, tables):
        cfg = read(case / "source_metadata/common_config.json")["effective_sofa_model"]
        self.clearance = cfg["contact_distance_m"]
        self.margin = 2 * cfg["alarm_distance_m"]
        self.radius = np.hypot(meta["diameter_m"]/2, meta["object_surface"]["height_m"]/2)
        self.weight = np.array([-9.81 * meta["mass_kg"], 0., 0.])
        stride = meta["dt_s"] / meta.get("native_dt_s", meta["dt_s"])
        if not np.isclose(stride, round(stride)) or stride < 1:
            raise ValueError("Unaligned cup query and native frame intervals")
        self.alpha = 1 - 1 / round(stride)
        self.commands = np.load(case / "base_command_xyz_m.npy")
        with np.load(case / "source_metadata/reference.npz") as ref:
            self.fingers = [Finger(j, geometry, ref[f"{side}_surface_triangles"], tables[j])
                            for j, side in enumerate(("left", "right"))]
        self.obj = geometry["body_id"] == 2
        self.points = geometry["sphere_local_m"]
        self.initial = geometry["sphere_initial_rotation"]
        center = geometry["sphere_initial_center_m"]
        self.offset = geometry["X"][self.obj].mean(0) - center
        self.previous = (geometry["X"].astype(float), center, self.initial)

    def predict(self, frame, positions, rotation, residual, gate):
        x = positions.astype(float)
        center = x[self.obj].mean(0) - rotation @ self.offset
        R = rotation @ self.initial
        last, pc, pr = self.previous
        # Keep only the upstream prediction. Refined outputs never feed into the next query.
        self.previous = (x, center, R)
        if self.alpha:
            last = last + self.alpha * (x - last)
            pc = pc + self.alpha * (center - pc)
            pr = Rotation.from_rotvec(self.alpha * Rotation.from_matrix(R @ pr.T).as_rotvec()).as_matrix() @ pr
        pre = [last[f.indices] for f in self.fingers]
        free = [(f.settling[frame] if frame <= 100 else f.sag) + f.offset + self.commands[frame, j]
                for j, f in enumerate(self.fingers)]
        args = (self.fingers, pre, free, self.points @ pr.T + pc, self.points @ R.T + center,
                center, self.radius, self.clearance, self.margin)
        patches, rows = contacts(*args)
        if gate and all(np.linalg.norm(p.normal) > 1e-10 for p in patches):
            patches, center = balance_z(*args, patches, rows, residual, self.weight)
        force = object_forces(patches, residual, self.weight, gate)
        result = x.copy()
        result[self.obj] += center - self.previous[1]
        for j, (finger, patch) in enumerate(zip(self.fingers, patches)):
            loads = patch.loads + patch.weights[:, None] * (-force[j] - patch.normal)
            result[finger.indices] = finger.shape(free[j], patch.nodes, loads)
        return result, force
