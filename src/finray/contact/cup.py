"""Pointwise cup contact in SI units. The reduced normal solve uses µm and mN."""
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from finray.data.protocol import read


class Patch(NamedTuple):
    normal: np.ndarray
    nodes: np.ndarray
    loads: np.ndarray
    weights: np.ndarray
    arm: np.ndarray
    moment: np.ndarray


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def candidates(x, faces, points, tree, margin):
    """Project samples onto outward-facing triangles within the search margin."""
    # Test per-vertex bounds before gathering triangle coordinates. A face
    # straddling a bound must survive even when no vertex lies inside the box.
    lo, hi = tree.mins - margin, tree.maxes + margin
    a, b, c = faces.T
    keep = np.ones(len(faces), dtype=bool)
    for dim in (2, 0, 1):
        below = x[:, dim] < lo[dim]
        above = x[:, dim] > hi[dim]
        keep &= ~(below[a] & below[b] & below[c])
        keep &= ~(above[a] & above[b] & above[c])
    idx = np.flatnonzero(keep)
    local = x[faces[idx]]
    center = local.mean(1)
    radius = np.linalg.norm(local - center[:, None], axis=-1).max(1)
    groups = tree.query_ball_point(center, radius + margin)
    fi = np.repeat(idx, [len(group) for group in groups])
    si = np.asarray([s for group in groups for s in group], int)
    a, b, c = x[faces[fi]].transpose(1, 0, 2)
    ab, ac, ap = b - a, c - a, points[si] - a
    aa, bb, cc = _dot(ab, ab), _dot(ab, ac), _dot(ac, ac)
    d, e = _dot(ab, ap), _dot(ac, ap)
    det = aa * cc - bb**2
    u, v = (cc*d - bb*e) / det, (aa*e - bb*d) / det
    bary = np.stack([1-u-v, u, v], axis=1)
    n = np.cross(ab, ac)
    n /= np.linalg.norm(n, axis=1)[:, None]
    gap = _dot(ap, n)
    keep = (bary.min(1) >= 1e-6) & (gap >= 0) & (gap < margin)
    return fi[keep], si[keep], bary[keep], -n[keep]


def merge_rows(first, extra, count):
    old = first[0] * count + first[1]
    new = ~np.isin(extra[0] * count + extra[1], old)
    if not new.any():
        return first
    return tuple(np.concatenate((a, b[new])) for a, b in zip(first, extra))


def solve_normal(compliance, gap):
    """Active-set complementarity. Fail explicitly on unresolved penetration."""
    active = np.zeros(len(gap), bool)
    for _ in range(4 * len(gap) + 10):
        force = np.zeros(len(gap))
        if active.any():
            try:
                force[active] = np.linalg.solve(compliance[np.ix_(active, active)], -gap[active])
            except np.linalg.LinAlgError:
                break
        if force.min() < -1e-8:
            active[force.argmin()] = False
            continue
        residual = gap + compliance @ force
        if residual.min() < -1e-6:
            active[residual.argmin()] = True
            continue
        if max(abs(force * residual)) <= 1e-5:
            return force
        break
    raise ValueError("Unconverged cup normal contact")


def patch(finger, free, points, rows, center, radius, clearance):
    fi, si, bary, normal = rows
    empty = Patch(np.zeros(3), np.empty(0, int), np.empty((0, 3)), np.empty(0),
                  np.zeros(3), np.zeros(3))
    if not len(fi):
        return empty
    tri = finger.faces[fi]
    obs = finger.mapping[tri]
    nodes = np.unique(obs[obs >= 0])
    row, col = np.nonzero(obs >= 0)
    local = np.searchsorted(nodes, obs[row, col])
    H = np.zeros((len(fi), len(nodes), 3))
    H[row, local] = bary[row, col, None] * normal[row]
    H = H.reshape(len(fi), -1)
    dof = (3 * nodes[:, None] + np.arange(3)).ravel()
    face_points = np.einsum("ij,ijk->ik", bary, free[tri])
    gap = (_dot(face_points - points[si], normal) - clearance) * 1e6
    if gap.min() >= -1e-6:
        return empty
    K = finger.G[np.ix_(dof, dof)].astype(float, copy=False)
    W = (H @ K @ H.T) * 1000
    lm = solve_normal(W, gap)
    loads = (H.T @ lm).reshape(-1, 3) * .001
    forces = lm[:, None] * normal * .001
    magnitude = np.linalg.norm(forces, axis=1)
    if not magnitude.sum():
        return empty
    pressure = magnitude / magnitude.sum()
    weights = np.zeros(len(nodes))
    np.add.at(weights, local, pressure[row] * bary[row, col])
    active = (np.linalg.norm(loads, axis=1) > 1e-14) | (weights > 1e-12)
    arm = pressure @ (points[si] - center) / radius
    moment = np.cross((points[si] - center) / radius, forces).sum(0)
    return Patch((lm @ normal) * .001, nodes[active], loads[active], weights[active], arm, moment)


def contacts(fingers, pre, free, prev, points, center, radius, clearance, margin):
    # The two fingers share rigid sample clouds and their spatial indices.
    before, after = cKDTree(prev), cKDTree(points)
    result, rows = [], []
    for f, x, unloaded in zip(fingers, pre, free):
        pairs = candidates(x, f.faces, prev, before, margin)
        p = patch(f, unloaded, points, pairs, center, radius, clearance)
        rebuilt = f.shape(unloaded, p.nodes, p.loads)
        extra = candidates(rebuilt, f.faces, points, after, margin)
        merged = merge_rows(pairs, extra, len(points))
        if merged is not pairs:
            p = patch(f, unloaded, points, merged, center, radius, clearance)
        rows.append(merged)
        result.append(p)
    return result, rows


def components(patches, residual):
    forces = np.stack([p.normal for p in patches])
    mag = np.linalg.norm(forces, axis=1)
    normals = forces / np.maximum(mag, 1e-20)[:, None]
    tangent = residual - (normals * residual).sum(1)[:, None] * normals
    return forces, tangent * (mag > 1e-12)[:, None], mag


def imbalance(patches, residual, weight):
    forces, tangent, mag = components(patches, residual)
    if (mag < 1e-10).any():
        return None
    moment = sum(p.moment for p in patches) + np.cross([p.arm for p in patches], tangent).sum(0)
    return np.r_[(forces + tangent).sum(0) - weight, moment] / np.linalg.norm(weight)


def balance_z(fingers, pre, free, prev, points, center, radius, clearance, margin,
              patches, rows, residual, weight):
    """Two bounded static corrections along Z. All candidate trials use the same input pose."""
    current = imbalance(patches, residual, weight)
    if current is None or np.linalg.norm(patches[0].arm - patches[1].arm) < 1e-8:
        return patches, center
    z = 0.
    axis = np.array([0., 0., .001])  # millimetres to metres
    for _ in range(2):
        delta = axis * (z + .01)
        try:
            trial = [patch(f, x, points + delta, pairs, center + delta, radius, clearance)
                     for f, x, pairs in zip(fingers, free, rows)]
            test = imbalance(trial, residual, weight)
        except ValueError:
            test = None
        jac = (test - current) / .01 if test is not None else np.zeros(6)
        step = -(jac @ current + .0001*z) / (jac @ jac + .0001)
        for scale in (1., .5, .25):
            target = np.clip(z + scale * step, -1., 1.)
            if abs(target - z) < 1e-7:
                continue
            delta = axis * target
            try:
                trial, pairs = contacts(fingers, pre, free, prev + delta, points + delta,
                                        center + delta, radius, clearance, margin)
            except ValueError:
                continue
            test = imbalance(trial, residual, weight)
            if test is not None and test @ test + .0001*target**2 < current @ current + .0001*z**2 - 1e-12:
                z, current, patches, rows = target, test, trial, pairs
                break
        else:
            break
    return patches, center + axis * z


def object_forces(patches, residual, weight, gate):
    """Project bilateral loads. Below the lift gate use lateral, yaw and support constraints."""
    normal, tangent, mag = components(patches, residual)
    load = normal + tangent
    if not (mag > 1e-12).all():
        return -load
    arms = np.stack([p.arm for p in patches])
    if gate:
        x, y, z = arms.T
        zeros = np.zeros(2)
        skew = np.array([[zeros, -z, y], [z, zeros, -x], [-y, x, zeros]])
        A = np.vstack((np.tile(np.eye(3), 2), np.hstack(skew.transpose(2, 0, 1))))
        delta = np.linalg.pinv(A, rcond=.2) @ (np.r_[weight, np.zeros(3)] - A @ load.ravel())
        return -(load + delta.reshape(2, 3))
    force = -load
    dz = arms[0, 2] - arms[1, 2]
    if abs(dz) > 1e-12:
        left = arms[:, 1] @ force[:, 2] / dz
        force[:, 1] = [left, -left]
    else:
        force[:, 1] -= force[:, 1].mean()
    force[:, 0] -= max(0., force[:, 0].sum() + weight[0]) / 2
    return force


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
