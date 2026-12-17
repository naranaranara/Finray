"""Contact of a compliant finger with a posed closed triangle mesh."""
import torch

from finray.contact import equilibrium as E


@torch.no_grad()
def _limiting_exit(mesh, start, travel, inside):
    """Select the first load at which all patch nodes clear the solid.

    Enumerate outward ray/triangle crossings. Check other nodes at the
    candidate load as a ray can enter another wall of a nonconvex object.
    The discrete face choice is held fixed for the implicit derivative.
    """
    speed = travel.norm(dim=1)
    if (inside & (speed == 0)).any():
        raise ValueError("Penetrating patch node has no displacement response")
    end = ((mesh.bound_radius + (start - mesh.bound_center).norm(dim=1)) /
           speed.clamp_min(1e-30))[speed > 0].max().item() * 1.001
    cap = min(.06, end)
    while True:
        delta = cap * travel
        lo = torch.minimum(start, start + delta).amin(0) - 1e-12
        hi = torch.maximum(start, start + delta).amax(0) + 1e-12
        gap = torch.maximum(lo - mesh.centroid, mesh.centroid - hi).clamp_min(0)
        ids = (gap.square().sum(1) <= mesh.face_radius.square() + 1e-22).nonzero().flatten()
        hits = []
        for faces in ids.split(max(1, 150_000 // len(start))):
            a, b, c = mesh.V[mesh.F[faces]].unbind(1)
            ab, ac = b-a, c-a
            arm = start[:, None] - a
            h = torch.linalg.cross(travel[:, None], ac[None])
            det = (ab*h).sum(-1)
            outward = det < -1e-15 * (ab.norm(dim=1)*ac.norm(dim=1)) * speed[:, None]
            inv = torch.where(outward, det, 1.).reciprocal()
            q = torch.linalg.cross(arm, ab[None])
            u = (arm*h).sum(-1)*inv
            v = (travel[:, None]*q).sum(-1)*inv
            t = (ac*q).sum(-1)*inv
            valid = outward & (u >= -1e-10) & (v >= -1e-10) & (u+v <= 1+1e-10) & (t >= 0) & (t <= cap)
            row, col = valid.nonzero(as_tuple=True)
            if len(row):
                hits.append((t[row,col], row, faces[col]))
        if hits:
            ts, rows, face = (torch.cat(parts) for parts in zip(*hits))
            first = ts.new_full((len(start),), torch.inf)
            first.scatter_reduce_(0, rows, ts, reduce="amin")
            candidates = (ts >= first[inside].max()).nonzero().flatten()
            for i in candidates[ts[candidates].argsort()]:
                if (mesh.distance(start + ts[i]*travel) >= -1e-11).all():
                    return rows[i], face[i]
        if cap >= end:
            raise RuntimeError("R2 could not resolve an outward crossing of the object mesh")
        cap = min(2*cap, end)


@torch.no_grad()
def _clip_rays(start, travel, planes):
    # Bound the temporary [nodes, planes] tensors for fine meshes and large patches.
    chunk = max(1, 1_500_000 // len(planes))
    if len(start) > chunk:
        parts = [_clip_rays(p, u, planes) for p, u in zip(start.split(chunk), travel.split(chunk))]
        return tuple(torch.cat(values) for values in zip(*parts))
    n = planes[:, :3]
    rem = planes[:, 3] - start @ n.T
    slope = travel @ n.T
    parallel = slope.abs() < 1e-15
    t = rem / torch.where(parallel, 1., slope)
    lower, lower_face = torch.where(slope < -1e-15, t, -torch.inf).max(1)
    upper, upper_face = torch.where(slope > 1e-15, t, torch.inf).min(1)
    valid = (lower < upper) & ~((rem < -1e-14) & parallel).any(1)
    return lower, upper, lower_face, upper_face, valid


@torch.no_grad()
def _solid_exit(mesh, start, travel):
    lo, hi, _, face, valid = _clip_rays(start, travel, mesh.planes)
    faces = mesh.planes[face]
    if mesh.cavity is not None:
        a, b, inner_face, _, cavity = _clip_rays(start, travel, mesh.cavity)
        cuts = cavity & (a < hi) & (b > lo)
        lower = torch.cat((lo, torch.maximum(lo,b)))
        upper = torch.cat((torch.where(cuts, torch.minimum(a,hi), hi), hi))
        faces = torch.cat((torch.where((cuts & (a < hi))[:,None],
                                       -mesh.cavity[inner_face], faces), faces))
        valid = torch.cat((valid, valid & cuts))
        lo, hi = lower, upper
    valid = valid & (hi > lo)
    # Each open interval is solid material along a nodal ray. Walk the
    # overlapping intervals covering zero; the final endpoint clears all nodes.
    t = lo.new_zeros(())
    endpoint = None
    for _ in range(len(lo)+1):
        inside = valid & (lo < t) & (t < hi)
        if not inside.any():
            return endpoint
        t, i = torch.where(inside, hi, -torch.inf).max(0)
        if not torch.isfinite(t):
            raise ValueError("Penetrating patch node has no outward displacement")
        endpoint = (i % len(start), faces[i])
    raise RuntimeError("Invalid ray intersection intervals")


def contact_load(mesh, start, response, rotation, normal, minimum=None):
    local = start.double() @ rotation
    travel = response.double() @ rotation
    zero = start.new_zeros(())
    floor, floor_slope = (zero, zero) if minimum is None else minimum
    # Start the clearance search at the first load allowed by the entry faces.
    # A larger load can enter a second wall of a nonconvex object.
    at_floor = local if minimum is None else local + floor * travel
    if mesh.planes is not None:
        exit_face = _solid_exit(mesh, at_floor, travel)
        if exit_face is None:
            return floor, floor_slope
        i, plane = exit_face
        n, intercept = plane[:3], plane[3]
    else:
        with torch.no_grad():
            inside = mesh.distance(at_floor.detach()) < -1e-12
            if not inside.any():
                return floor, floor_slope
            i, face = _limiting_exit(mesh, at_floor.detach(), travel.detach(), inside)
        n = mesh.face_normal[face]
        intercept = n.dot(mesh.V[mesh.F[face, 0]])
    denom = n.dot(travel[i])
    magnitude = (intercept - n.dot(local[i])) / denom
    stiffness = normal[2] * (rotation @ n)[2] / denom
    return magnitude.to(start), stiffness.to(start)


class MeshFinger:
    """Reuse the translated/rotated broad phase throughout the Z root solve."""
    def __init__(self, finger, mesh, center, rotation, closing_motion=None):
        self.has_initial_patch = False
        self.finger, self.mesh = finger, mesh
        self.closing = None
        if closing_motion is not None and (mesh.planes is None or mesh.cavity is not None):
            if closing_motion.norm() > 0:
                self.closing = closing_motion.detach().double()
        with torch.no_grad():
            local = (finger.sag.double() - center.double()) @ rotation
            delta = torch.maximum(mesh.lower-local, local-mesh.upper)
            # Outside the box this is a distance lower bound. Interior points
            # stay in the broad phase, including points deep inside the solid.
            lower = delta.clamp_min(0).norm(dim=1)
            lower = torch.maximum(lower, (local-mesh.bound_center).norm(dim=1)-mesh.bound_radius)
            self.lower = lower - E.BRACKET - 2e-7
            if self.closing is not None:
                self.lower -= self.closing.norm()
            self.core = (self.lower <= E.PATCH).nonzero().flatten()

    def patch(self, center, rotation):
        finger, mesh = self.finger, self.mesh
        center = center.double()
        nodes = self.core
        relative = finger.sag[nodes] - center
        for step in range(E.UPDATES + 1):
            if not len(nodes):
                return E.Patch(nodes, finger.sag.new_empty(0), finger.sag.new_zeros(3), center.new_zeros(()))
            gap, normals, closest, corrected = mesh.contact_query(relative, rotation, self.closing, E.PATCH)
            if step == 0:
                constrained = nodes[corrected]
                entry_normals = normals[corrected]
                entry_gaps = gap[corrected]
            keep = gap < E.PATCH
            if step == 0:
                self.has_initial_patch = bool(keep.any())
            nodes = nodes[keep]
            if not len(nodes):
                return E.Patch(nodes, finger.sag.new_empty(0), finger.sag.new_zeros(3), center.new_zeros(()))
            w = (1 - gap[keep].clamp_min(0) / E.PATCH).to(center)
            weights = w / w.sum()
            normal = (weights[:, None] * normals[keep].to(center)).sum(0)
            normal = normal / normal.norm().clamp_min(1e-20)
            cols = finger.dofs(nodes)
            response = finger.displacement(nodes, cols, weights, normal)
            minimum = None
            if len(constrained):
                # A node can be inside the cavity after crossing a thin wall.
                # Its unilateral constraint still belongs to the entry face.
                where = torch.searchsorted(constrained, nodes).clamp_max(len(constrained)-1)
                tracked = constrained[where] == nodes
                n = entry_normals[where]
                slope_n = (n * response.double()).sum(1)
                if (tracked & (entry_gaps[where] < 0) & (slope_n <= 1e-15)).any():
                    # Preserve the support for the learned residual, and expose
                    # that this trial has no feasible one-direction R2 load.
                    return E.Patch(nodes, weights.to(finger.sag), finger.sag.new_zeros(3),
                                   center.new_zeros(()), valid=False)
                active = tracked & (slope_n > 1e-15)
                roots = torch.where(active, -entry_gaps[where] / torch.where(active,slope_n,1.), 0.)
                extra, idx = roots.max(0)
                if extra > 0:
                    minimum = extra, normal[2] * n[idx,2] / slope_n[idx]
            magnitude, slope = contact_load(mesh, finger.sag[nodes]-center, response,
                                            rotation, normal, minimum)
            if step == E.UPDATES:
                arm = (weights.double()[:, None] * closest[keep]).sum(0)
                return E.Patch(nodes, weights.to(finger.sag), (magnitude*normal).to(finger.sag), slope, arm)
            with torch.no_grad():
                nodes = (self.lower <= E.PATCH + finger.bound*magnitude.detach()).nonzero().flatten()
            relative = finger.sag[nodes]-center + magnitude*finger.displacement(nodes, cols, weights, normal)
