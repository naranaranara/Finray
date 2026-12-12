import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .geometry import CLEARANCE, orient, witness
from .solver import contact_impulses
from .finger_step import BatchStep, DeformableStep, SphereStep, FreeMotionSystem

DT = .01
SIDES = ("left","right")

class Finger:
    def __init__(self, side, directory):
        with np.load(directory / "source_metadata/reference.npz") as ref:
            self.rest = ref[side + "_X_m"]
            tets = ref[side + "_tetrahedra"]
            self.faces = orient(ref[side + "_surface_triangles"], tets, self.rest)
            constrained = ref[side + "_constrained_indices"]
        meta = json.loads((directory / "source_metadata/common_config.json").read_bytes())
        mat = meta["effective_sofa_model"]
        x = torch.from_numpy(self.rest)
        fixed = torch.zeros_like(x, dtype=torch.bool)
        fixed[constrained.astype(int)] = True
        zero = torch.zeros_like(x)
        d = DeformableStep(x, torch.from_numpy(tets.astype("int64")), x, zero, fixed, zero,
                           meta["material_density_kg_m3"], mat["young_pa"], mat["poisson"], zero)
        z = zero[0]
        self.system = FreeMotionSystem(d, SphereStep(z, torch.eye(3, dtype=x.dtype), z, z, .001, .015, z, z), z, DT)
        self.cache = {}

    def compliance(self, h):
        if h.face not in self.cache:
            self.cache[h.face] = self.system.surface_response(h.nodes, np.eye(9).reshape(3, 3, 9)).reshape(9, 9)
        interp = np.kron(h.w[None, :], np.eye(3))
        return interp @ self.cache[h.face] @ interp.T


def basis(n):
    t = np.eye(3)[np.argmin(abs(n))]
    t = t - n * (t @ n)
    t /= np.linalg.norm(t)
    return np.stack([n, t, np.cross(n, t)])


def contact_row(arm, n, gap, relative, compliance, mu):
    frame = basis(n)
    jac = np.column_stack((frame, np.cross(arm, frame)))
    free = frame @ relative / DT
    free[0] = (gap - CLEARANCE) / DT
    return jac, free, frame @ compliance @ frame.T, mu


class Case:
    def __init__(self, folder, case_data):
        self.cid = folder.name
        self.c = case_data
        with np.load(folder/"geometry.npz") as g, np.load(folder/"source_metadata/reference.npz") as r:
            self.center = g["sphere_initial_center_m"]
            self.rotation = g["sphere_initial_rotation"]
            self.local = r["sphere_collision_local_m"]
        self.seed_rot = self.c["rot"] @ self.rotation
        mask = self.c["projected"]
        self.protected = mask & np.r_[False,mask[:-1]]
        assert not np.any(self.protected[:-1] & ~self.protected[1:])
        radius,mass = self.c["ctrl"][0,18:20]
        self.inverse = np.r_[np.full(3,1/mass),np.full(3,1/(.4*mass*radius**2))]
        self.twist = np.zeros(6)
        self.force = np.zeros((650,2,3))
        self.centers = np.empty((650,3))
        self.rotations = np.empty((650,3,3))
        self.last_change = np.zeros(650)
        self.pairs = np.full((650,2,2),-1,int)

    def step(self, i, fingers, free_skin, old_skin, loads, contact_model):
        if self.protected[i]:
            for j,side in enumerate(SIDES):
                nodes = self.c[f"{side}_{i+1}_nodes"]
                weights = self.c[f"{side}_{i+1}_weights"]
                loads[j][nodes] = weights[:,None]*self.c["force"][i,j]
            self.force[i] = -self.c["force"][i]
            self.centers[i], self.rotations[i] = self.c["center"][i], self.seed_rot[i]
            return
        u = self.c["ctrl"][i]
        self.twist[:3] += DT*u[15:18]
        free = self.center + DT*self.twist[:3]
        rfree = Rotation.from_rotvec(DT*self.twist[3:]).as_matrix() @ self.rotation
        arms = self.local @ self.rotation.T
        points = self.local @ rfree.T + free
        travel = points - (arms+self.center)
        rows, hits = [], []
        dist = points[:,0]-u[22]
        for a in np.flatnonzero(dist<.001)[np.argsort(dist[dist<.001])]:
            rows.append(contact_row(arms[a],np.array([1.,0.,0.]),dist[a],travel[a],np.zeros((3,3)),u[21]))
        for j,finger in enumerate(fingers):
            x = free_skin[j]
            hit = witness(x, finger.faces, free, points)
            if hit is not None:
                rel = travel[hit.sample] - hit.w @ (x[hit.nodes]-old_skin[j][hit.nodes])
                hits.append((len(rows),j,hit))
                rows.append(contact_row(arms[hit.sample],hit.n,hit.gap,rel,finger.compliance(hit),u[20]))
                self.pairs[i,j] = [hit.sample,hit.face]
        rows = contact_model(self, i, rows, hits, fingers, free_skin, old_skin, points, travel)
        correction, impulses, self.last_change[i] = contact_impulses(rows,self.inverse)
        self.twist += correction
        self.center = self.center + DT*self.twist[:3]
        self.rotation = Rotation.from_rotvec(DT*self.twist[3:]).as_matrix() @ self.rotation
        self.centers[i], self.rotations[i] = self.center, self.rotation
        for row,j,hit in hits:
            f = basis(hit.n).T @ impulses[row] / DT
            self.force[i,j] = f
            loads[j][hit.nodes] = -hit.w[:,None]*f

class Side:
    def __init__(self, j, cases, folder, device):
        self.s = BatchStep(SIDES[j],len(cases),device,folder)
        self.commands,self.velocities,self.gravity = [
            self.s.x.new_tensor(np.stack(seq)) for seq in (
                [c.c["cmd"][:,j] for c in cases], [c.c["cmd_v"][:,j] for c in cases],
                [c.c["ctrl"][:,15:18] for c in cases])]
        self.old = self.s.q.cpu().numpy()

    def free(self,i):
        self.q0,self.v0=self.s.q.clone(),self.s.v
        self.operator=self.s.linearize()
        self.s.advance(torch.zeros_like(self.s.q),self.gravity[:,i],self.commands[:,i],self.velocities[:,i],
                       operator=self.operator)
        return self.s.q.cpu().numpy()

    def commit(self,i,load):
        if np.any(load):
            self.s.q,self.s.v=self.q0,self.v0
            self.s.advance(self.s.x.new_tensor(load),self.gravity[:,i],self.commands[:,i],self.velocities[:,i],
                           operator=self.operator)
        self.operator=None
        self.old=self.s.q.cpu().numpy()
