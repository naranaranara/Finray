"""Rigid-object contact surfaces in the local centre-of-mass frame.

One interface for every rigid object. The object is a closed, consistently
oriented triangle mesh in its local frame; a pose (rotation R, translation t,
world = R @ local + t) places it in the world. Queries return, for each world
point, the signed distance to the surface (negative inside), the outward unit
normal (the distance gradient) and the closest surface point.

The sign uses angle-weighted pseudo-normals of the closest feature (face, edge
or vertex), which is exact for closed meshes (Baerentzen and Aanaes, IEEE TVCG
2005). The nearest face is searched without gradients; the closest point on
that face is then recomputed with autograd, so distances are differentiable in
the query points, the pose and the mesh vertices.

`cutoff` is a pure speed-up with an explicit contract: every distance
d <= cutoff (including every negative value) is exact, and d > cutoff is
reported as +inf with a zero normal and the query point as closest point.
"""

import math

import torch

FACE, VERT_A, VERT_B, VERT_C, EDGE_AB, EDGE_BC, EDGE_CA = range(7)
_PAIR_BUDGET = 4_000_000  # point-face pairs evaluated per block


def _normalize(v):
    return v / v.norm(dim=-1, keepdim=True)


def _closest_on_triangles(p, a, b, c):
    """Closest point on triangles abc to points p (broadcast) and the feature region.

    Region order and formulas follow Ericson, Real-Time Collision Detection, 5.1.5.
    """
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    def ratio(num, den):
        safe = torch.where(den != 0, den, torch.ones_like(den))
        return torch.where(den != 0, num / safe, torch.zeros_like(num))

    t_ab = ratio(d1, d1 - d3)
    t_ac = ratio(d2, d2 - d6)
    t_bc = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    total = va + vb + vc
    v, w = ratio(vb, total), ratio(vc, total)

    in_a = (d1 <= 0) & (d2 <= 0)
    in_b = (d3 >= 0) & (d4 <= d3)
    in_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    in_c = (d6 >= 0) & (d5 <= d6)
    in_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    in_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)

    # Apply in reverse priority so the first matching Ericson test wins.
    point = a + v[..., None] * ab + w[..., None] * ac
    region = torch.full(point.shape[:-1], FACE, dtype=torch.long, device=p.device)
    for mask, value, code in (
        (in_bc, b + t_bc[..., None] * (c - b), EDGE_BC),
        (in_ac, a + t_ac[..., None] * ac, EDGE_CA),
        (in_c, c.expand_as(point), VERT_C),
        (in_ab, a + t_ab[..., None] * ab, EDGE_AB),
        (in_b, b.expand_as(point), VERT_B),
        (in_a, a.expand_as(point), VERT_A),
    ):
        point = torch.where(mask[..., None], value, point)
        region = torch.where(mask, torch.full_like(region, code), region)
    return point, region


def check_closed(faces, n_vertices):
    """Raise unless every directed edge occurs once and its reverse also occurs once."""
    f = faces
    directed = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = directed[:, 0] * n_vertices + directed[:, 1]
    if torch.unique(key).numel() != key.numel():
        raise ValueError("mesh has a repeated directed edge (non-manifold or inconsistent orientation)")
    reverse = directed[:, 1] * n_vertices + directed[:, 0]
    if not torch.isin(reverse, key).all():
        raise ValueError("mesh is not closed: some edge has no opposite half-edge")


class SurfaceMesh:
    """Closed triangle mesh with signed-distance, normal and closest-point queries."""

    def __init__(self, vertices, faces, *, dtype=torch.float64, device=None):
        V = torch.as_tensor(vertices, dtype=dtype, device=device)
        F = torch.as_tensor(faces, dtype=torch.long, device=V.device)
        if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3:
            raise ValueError("vertices must be [N, 3] and faces [M, 3]")
        if not len(V) or not len(F) or not V.isfinite().all() or F.min() < 0 or F.max() >= len(V):
            raise ValueError("A rigid surface needs finite vertices and valid triangle indices")
        check_closed(F, len(V))
        a, b, c = V[F].unbind(1)
        cross = torch.linalg.cross(b - a, c - a)
        double_area = cross.norm(dim=1)
        if not (double_area > 0).all():
            raise ValueError("mesh has a degenerate face")
        volume = (a * torch.linalg.cross(b, c)).sum() / 6
        if not volume > 0:
            raise ValueError("faces must be oriented outward (positive enclosed volume)")
        self.planes = None
        self.cavity = None
        self.segments = None
        self.V, self.F = V, F
        self.volume = float(volume)
        self.face_normal = cross / double_area[:, None]

        vertex_normal = torch.zeros_like(V)
        for k in range(3):
            p, q, r = V[F[:, k]], V[F[:, (k + 1) % 3]], V[F[:, (k + 2) % 3]]
            e1, e2 = q - p, r - p
            angle = torch.atan2(torch.linalg.cross(e1, e2).norm(dim=1), (e1 * e2).sum(1))
            vertex_normal.index_add_(0, F[:, k], angle[:, None] * self.face_normal)
        self.vertex_normal = _normalize(vertex_normal)

        # Edge k of face f joins F[f, k] and F[f, (k + 1) % 3]; matches EDGE_AB/BC/CA.
        ends = torch.stack([F, F.roll(-1, dims=1)], dim=-1)
        key = ends.min(-1).values * len(V) + ends.max(-1).values
        unique, inverse = torch.unique(key.flatten(), return_inverse=True)
        edge_sum = torch.zeros(len(unique), 3, dtype=V.dtype, device=V.device)
        edge_sum.index_add_(0, inverse, self.face_normal.repeat_interleave(3, dim=0))
        self.edge_normal = _normalize(edge_sum)[inverse].view(len(F), 3, 3)

        self.centroid = (a + b + c) / 3
        self.face_radius = torch.stack([(x - self.centroid).norm(dim=1) for x in (a, b, c)], 1).amax(1)
        self.lower, self.upper = V.amin(0), V.amax(0)
        self.bound_center = (self.lower + self.upper) / 2
        self.bound_radius = (V - self.bound_center).norm(dim=1).max()

    @property
    def device(self):
        return self.V.device

    def to(self, device):
        out = object.__new__(SurfaceMesh)
        for name, value in vars(self).items():
            setattr(out, name, value.to(device) if torch.is_tensor(value) else value)
        return out

    # ------------------------------------------------------------------ search
    @torch.no_grad()
    def _nearest_faces(self, p, faces=None):
        """Index of the nearest face (among `faces`, default all) for each point in p."""
        faces = torch.arange(len(self.F), device=p.device) if faces is None else faces
        best_d2 = torch.full((len(p),), math.inf, dtype=p.dtype, device=p.device)
        best_f = torch.zeros(len(p), dtype=torch.long, device=p.device)
        step = max(1, _PAIR_BUDGET // max(1, len(p)))
        for start in range(0, len(faces), step):
            ids = faces[start:start + step]
            a, b, c = (self.V[self.F[ids, k]][None] for k in range(3))
            q, _ = _closest_on_triangles(p[:, None], a, b, c)
            d2 = (q - p[:, None]).square().sum(-1)
            value, arg = d2.min(1)
            better = value < best_d2
            best_d2 = torch.where(better, value, best_d2)
            best_f = torch.where(better, ids[arg], best_f)
        return best_f, best_d2

    @torch.no_grad()
    def _search(self, p, cutoff, block):
        """Nearest face per point; with a cutoff, faces are culled per spatial block."""
        if self.segments is not None:
            return self._sector_search(p, cutoff)
        n = len(p)
        if cutoff is None:
            face = torch.empty(n, dtype=torch.long, device=p.device)
            for start in range(0, n, block):
                face[start:start + block], _ = self._nearest_faces(p[start:start + block])
            return face, torch.ones(n, dtype=torch.bool, device=p.device)
        # Points farther than the cutoff from the bounding box or bounding sphere are
        # outside with d > cutoff.
        gap = torch.maximum(torch.maximum(self.lower - p, p - self.upper).clamp_min(0).norm(dim=1),
                            (p - self.bound_center).norm(dim=1) - self.bound_radius)
        near = gap <= cutoff
        face = torch.zeros(n, dtype=torch.long, device=p.device)
        resolved = torch.zeros(n, dtype=torch.bool, device=p.device)
        candidates = near.nonzero(as_tuple=True)[0]
        if candidates.numel():
            spread = p[candidates].amax(0) - p[candidates].amin(0)
            order = candidates[p[candidates, int(spread.argmax())].argsort()]
            for start in range(0, len(order), block):
                ids = order[start:start + block]
                q = p[ids]
                lo, hi = q.amin(0) - cutoff, q.amax(0) + cutoff
                box_gap = torch.maximum(lo - self.centroid, self.centroid - hi).clamp_min(0).norm(dim=1)
                faces = (box_gap <= self.face_radius).nonzero(as_tuple=True)[0]
                if faces.numel() == 0:
                    continue
                f, d2 = self._nearest_faces(q, faces)
                # A hit within the cutoff is exact: every nearer face also passed the cull.
                ok = d2 <= cutoff * cutoff
                face[ids[ok]] = f[ok]
                resolved[ids[ok]] = True
        # Unresolved points inside the box may be deep inside; search all faces for the sign.
        rest = (near & ~resolved).nonzero(as_tuple=True)[0]
        for start in range(0, len(rest), block):
            ids = rest[start:start + block]
            face[ids], _ = self._nearest_faces(p[ids])
        return face, near

    @torch.no_grad()
    def _sector_search(self, p, cutoff):
        # A revolved mesh repeats each meridian strip in every sector. Reflecting
        # an off-sector closest point into the query's sector never increases
        # distance; each trapezoid is planar, independent of its diagonal.
        mask = torch.ones(len(p), dtype=torch.bool, device=p.device)
        if cutoff is not None:
            box = torch.maximum(self.lower - p, p - self.upper).clamp_min(0)
            mask = ((box.square().sum(1) <= cutoff**2) &
                    ((p - self.bound_center).norm(dim=1) <= self.bound_radius + cutoff))
        ids = mask.nonzero().flatten()
        faces = torch.zeros(len(p), dtype=torch.long, device=p.device)
        profile = self.meridian
        a, b = profile[:-1], profile[1:]
        dx, du, dv = (b-a).unbind(1)
        for block in ids.split(max(1, 128_000 // len(a))):
            if not block.numel():
                continue
            q = p[block]
            angle = torch.atan2(q[:, 2], q[:, 1])
            sector = torch.floor(angle * (self.segments / (2 * math.pi))).long() % self.segments
            mid = (sector.to(q.dtype)+.5)*(2*math.pi/self.segments)
            u = q[:,1]*mid.cos() + q[:,2]*mid.sin()
            v = q[:,2]*mid.cos() - q[:,1]*mid.sin()
            x0, u0, v0 = (q[:,0,None]-a[:,0], u[:,None]-a[:,1], v.abs()[:,None]-a[:,2])
            # The strip is a trapezoid in the (meridian, azimuthal) plane.
            # Its nearest point is on the interior/end or on the nearer sloping edge.
            dot = x0*dx + u0*du
            denom = dx.square()+du.square()
            t = (dot/denom).clamp(0,1)
            seam = ((dot+v0*dv)/(denom+dv.square())).clamp(0,1)
            over = (v0-t*dv).clamp_min(0)
            flat2 = (x0-t*dx).square()+(u0-t*du).square()+over.square()
            edge2 = (x0-seam*dx).square()+(u0-seam*du).square()+(v0-seam*dv).square()
            strip = torch.minimum(flat2,edge2).argmin(1)
            idx = torch.arange(len(q),device=q.device)
            edge = edge2[idx,strip]<flat2[idx,strip]
            fraction = torch.where(edge,seam[idx,strip],t[idx,strip])
            extent = a[strip,2]+fraction*dv[strip]
            across = v.sign()*torch.where(edge,extent,torch.minimum(v.abs(),extent))
            diagonal = -a[strip,2]+fraction*(a[strip,2]+b[strip,2])
            second = (across<diagonal) & (strip>0) & (strip<len(a)-1)
            faces[block] = (self.strip_start[strip]+second.long())*self.segments+sector
        return faces, mask

    # ------------------------------------------------------------------ queries
    def query(self, points, rotation=None, translation=None, *, cutoff=None, block=512):
        """Signed distance [n], outward unit normal [n, 3] and closest point [n, 3] in world frame."""
        p = points.to(self.V.dtype)
        if rotation is not None:
            R = rotation.to(p.dtype)
            t = translation.to(p.dtype) if translation is not None else p.new_zeros(3)
            local = (p - t) @ R  # R^T (p - t) for row vectors
        else:
            R, t = None, None
            local = p if translation is None else p - translation.to(p.dtype)
        face, considered = self._search(local.detach(), cutoff, block)

        tri = self.F[face]
        a, b, c = self.V[tri[:, 0]], self.V[tri[:, 1]], self.V[tri[:, 2]]
        closest, region = _closest_on_triangles(local, a, b, c)
        pseudo = self.face_normal[face]
        for code, k in ((VERT_A, 0), (VERT_B, 1), (VERT_C, 2)):
            pseudo = torch.where((region == code)[:, None], self.vertex_normal[tri[:, k]], pseudo)
        for code, k in ((EDGE_AB, 0), (EDGE_BC, 1), (EDGE_CA, 2)):
            pseudo = torch.where((region == code)[:, None], self.edge_normal[face, k], pseudo)

        diff = local - closest
        squared = diff.square().sum(-1)
        sign = torch.where((diff * pseudo).sum(-1) < 0, -1.0, 1.0).to(p.dtype)
        r = torch.sqrt(squared + 1e-30)
        normal = torch.where((r > 1e-12)[:, None], sign[:, None] * diff / r[:, None], pseudo)
        distance = torch.where(r > 1e-12, sign * r, (diff * pseudo).sum(-1))

        if cutoff is not None:
            outside = ~considered | (distance > cutoff)
            distance = torch.where(outside, torch.full_like(distance, math.inf), distance)
            normal = torch.where(outside[:, None], torch.zeros_like(normal), normal)
            closest = torch.where(outside[:, None], local, closest)
        if R is not None:
            normal = normal @ R.T
            closest = closest @ R.T + t
        elif translation is not None:
            closest = closest + translation.to(p.dtype)
        return distance, normal, closest

    @torch.no_grad()
    def _entry_faces(self, points, closing):
        """First entering triangle on the segment from points-closing to points."""
        # Broad phase on both the orientation and the swept box. Select faces
        # without gradients; reconstruct normals and contact points afterwards.
        lower = points.amin(0) - closing.clamp_min(0)
        upper = points.amax(0) - closing.clamp_max(0)
        box = torch.maximum(lower-self.centroid, self.centroid-upper).clamp_min(0)
        toward = self.face_normal @ closing < -1e-10 * closing.norm()
        faces = (toward & (box.norm(dim=1) <= self.face_radius+1e-12)).nonzero().flatten()
        first = points.new_full((len(points),), torch.inf)
        chosen = torch.full_like(first, -1, dtype=torch.long)
        origin = points - closing
        for group in faces.split(max(1, 150_000 // len(points))):
            if not len(group):
                continue
            a,b,c = self.V[self.F[group]].unbind(1)
            ab, ac = b-a, c-a
            h = torch.linalg.cross(closing.expand_as(ac), ac)
            det = (ab*h).sum(1)
            diff = origin[:,None] - a
            u = (diff*h).sum(2) / det
            cross = torch.linalg.cross(diff, ab[None])
            v = (cross*closing).sum(2) / det
            t = (cross*ac).sum(2) / det
            hit = (u>=-1e-10) & (v>=-1e-10) & (u+v<=1+1e-10) & (t>=0) & (t<=1)
            value, j = torch.where(hit, t, torch.inf).min(1)
            closer = value < first
            chosen = torch.where(closer, group[j], chosen)
            first = torch.minimum(first, value)
        return chosen

    def contact_query(self, points, rotation, closing, cutoff):
        """Contact gap on the approached wall, including points past that wall.

        The stroke is the relative closing displacement in world coordinates.
        Leave the ordinary signed-distance query untouched for geometry metrics.
        """
        if closing is None:
            gap, n, cp = self.query(points, rotation, cutoff=cutoff)
            return gap, n, cp, torch.zeros_like(gap, dtype=torch.bool)
        gap, n, cp = self.query(points, rotation, cutoff=cutoff+float(closing.norm()))
        back = (torch.isfinite(gap) & ((n @ closing) > 0)).nonzero().flatten()
        corrected = torch.zeros_like(gap, dtype=torch.bool)
        if len(back):
            local = points[back].double() @ rotation
            faces = self._entry_faces(local.detach(), closing @ rotation.detach())
            hit = faces >= 0
            ids = back[hit]
            if len(ids):
                faces = faces[hit]
                a,b,c = self.V[self.F[faces]].unbind(1)
                point, _ = _closest_on_triangles(local[hit], a, b, c)
                outward = self.face_normal[faces]
                gap = gap.index_copy(0, ids, ((local[hit]-a)*outward).sum(1))
                n = n.index_copy(0, ids, outward @ rotation.T)
                cp = cp.index_copy(0, ids, point @ rotation.T)
                corrected[ids] = True
        return gap, n, cp, corrected

    @torch.no_grad()
    def triangle_gaps(self, triangles, rotation, center, cutoff, required=None, tolerance=2e-6):
        """Minimum signed gap on each finger face, to the specified accuracy.

        Unneeded faces with a proven gap above cutoff return infinity.
        """
        mid = triangles.mean(1)
        radius = (triangles-mid[:,None]).norm(dim=2).amax(1)
        d = self.distance(mid,rotation,center,cutoff=cutoff+float(radius.max()))
        selected = d-radius <= cutoff
        if required is not None:
            selected |= required
        ids = selected.nonzero().flatten()
        best = torch.full_like(d,torch.inf)
        for group in ids.split(128):
            tri, owner = triangles[group], group
            while len(tri):
                mid = tri.mean(1)
                gap,n,_ = self.query(mid,rotation,center)
                best.scatter_reduce_(0,owner,gap,reduce="amin")
                radius = (tri-mid[:,None]).norm(dim=2).amax(1)
                keep = gap-radius < best[owner]-tolerance
                tri,owner,n = tri[keep],owner[keep],n[keep]
                # A plane supporting the entire solid is a lower bound even
                # for penetrating triangles. This resolves a flat wall at once.
                bounds = []
                for normal, face in zip(n.split(128),tri.split(128)):
                    support = (self.V @ (normal @ rotation).T).amax(0)
                    bounds.append(((face-center)*normal[:,None]).sum(2).amin(1)-support)
                keep = torch.cat(bounds) < best[owner]-tolerance
                a,b,c = tri[keep].unbind(1)
                ab,bc,ca = (a+b)/2,(b+c)/2,(c+a)/2
                tri = torch.cat([torch.stack(v,1) for v in
                                 ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))])
                owner = owner[keep].repeat(4)
        return best

    def distance(self, points, rotation=None, translation=None, **kwargs):
        return self.query(points, rotation, translation, **kwargs)[0]

    def normal(self, points, rotation=None, translation=None, **kwargs):
        return self.query(points, rotation, translation, **kwargs)[1]

    def closest(self, points, rotation=None, translation=None, **kwargs):
        return self.query(points, rotation, translation, **kwargs)[2]


# ---------------------------------------------------------------------- builders
def revolve(profile, segments):
    """Closed surface of revolution about the local X axis.

    `profile` is a sequence of (r, x) points that starts and ends on the axis
    (r = 0) and traces the solid's boundary in the r >= 0 half-plane. A point
    at angle theta maps to (x, r cos theta, r sin theta). Orientation is fixed
    outward afterwards by the enclosed-volume sign.
    """
    if not isinstance(segments, int) or segments < 3:
        raise ValueError("A revolution requires at least three sectors")
    prof = [(float(r), float(x)) for r, x in profile]
    if prof[0][0] != 0 or prof[-1][0] != 0 or any(r <= 0 for r, _ in prof[1:-1]):
        raise ValueError("profile must start and end on the axis with r > 0 in between")
    theta = torch.arange(segments, dtype=torch.float64) * (2 * math.pi / segments)
    vertices, rings = [], []
    for r, x in prof:
        start = sum(len(v) for v in vertices)
        if r == 0:
            vertices.append(torch.tensor([[x, 0.0, 0.0]], dtype=torch.float64))
            rings.append(torch.tensor([start]))
        else:
            ring = torch.stack([torch.full_like(theta, x), r * theta.cos(), r * theta.sin()], 1)
            vertices.append(ring)
            rings.append(start + torch.arange(segments))
    faces = []
    for lower, upper in zip(rings[:-1], rings[1:]):
        nxt = torch.arange(segments).roll(-1)
        if len(lower) == 1:
            faces.append(torch.stack([lower.expand(segments), upper[nxt], upper], 1))
        elif len(upper) == 1:
            faces.append(torch.stack([lower, lower[nxt], upper.expand(segments)], 1))
        else:
            faces.append(torch.stack([lower, lower[nxt], upper[nxt]], 1))
            faces.append(torch.stack([lower, upper[nxt], upper], 1))
    V, F = torch.cat(vertices), torch.cat(faces)
    a, b, c = V[F].unbind(1)
    if (a * torch.linalg.cross(b, c)).sum() < 0:
        F = F.flip(1)
    return V, F


def sphere_mesh(radius, rings=128, segments=256):
    """UV sphere centred at the origin (the SOFA sphere local frame)."""
    if radius <= 0 or not isinstance(rings, int) or rings < 2:
        raise ValueError("A sphere requires a positive radius and at least two rings")
    phi = torch.linspace(0, math.pi, rings + 1, dtype=torch.float64)
    profile = [(0.0, -radius)] + [(radius * float(s), -radius * float(c))
                                  for s, c in zip(phi[1:-1].sin(), phi[1:-1].cos())] + [(0.0, radius)]
    return revolve(profile, segments)


def cup_mesh(outer_diameter, com_above_base, *, height=0.040, wall=0.0012, base=0.002, segments=512):
    """Solid open cup about local X with the origin at the centre of mass.

    Same geometry and frame as the SOFA cup generator: x = height above the
    sole minus the COM height, radial coordinates in (y, z).
    """
    R, h, c = outer_diameter / 2, height, com_above_base
    profile = [(0.0, -c), (R, -c), (R, h - c), (R - wall, h - c), (R - wall, base - c), (0.0, base - c)]
    return revolve(profile, segments)

def mesh_spec(spec, radius):
    """Resolve a sphere's case radius and tessellation for replay and scoring."""
    if spec["kind"] not in ("sphere", "sphere_mesh"):
        return dict(spec)
    params = dict(spec)
    params["kind"] = "sphere_mesh"
    params.setdefault("radius_m", float(radius))
    if not math.isclose(params["radius_m"], float(radius), rel_tol=0., abs_tol=1e-8):
        raise ValueError("Sphere surface radius differs from the case controls")
    params.setdefault("rings", 128)
    params.setdefault("segments", 256)
    return params


def build_surface(spec, device, folder=None):
    """Build a fixed rigid mesh. Dimensions and NPZ vertices are in metres."""
    import numpy as np
    kind = spec["kind"]
    if kind == "mesh":
        from pathlib import Path
        with np.load(Path(folder or ".") / spec["path"], allow_pickle=False) as f:
            return SurfaceMesh(f["vertices"], f["faces"], device=device)
    if kind == "cup":
        diameter = spec["outer_diameter_m"]
        h, w, b = (spec.get(k, v) for k, v in
                   (("height_m", .040), ("wall_thickness_m", .0012), ("base_thickness_m", .002)))
        if not (0 < w < diameter / 2 and 0 < b < h):
            raise ValueError("Invalid solid cup dimensions")
        outer, inner = (diameter / 2)**2, (diameter / 2 - w)**2
        com = spec.get("com_above_base_m",
                       (outer*h*h - inner*(h*h-b*b)) / (2*(outer*h-inner*(h-b))))
        segments = spec.get("segments", 512)
        data = cup_mesh(diameter, com, height=h, wall=w, base=b, segments=segments)
    elif kind == "sphere_mesh":
        segments = spec.get("segments", 256)
        data = sphere_mesh(spec["radius_m"], rings=spec.get("rings", 128), segments=segments)
    else:
        raise ValueError(f"Unknown object surface kind {kind!r}")
    mesh = SurfaceMesh(*data, device=device)
    mesh.segments = segments
    # First vertex of each ring lies on local +Y. Project the meridian and
    # half-width into the frame through the centre of a sector.
    rings = torch.cat((mesh.V[:1],mesh.V[1:-1:segments],mesh.V[-1:]))
    half = math.pi/segments
    mesh.meridian = torch.stack((rings[:,0],rings[:,1]*math.cos(half),rings[:,1]*math.sin(half)),1)
    mesh.strip_start = (2*torch.arange(len(rings)-1,device=mesh.device)-1).clamp_min(0)
    # Exact half spaces of the generated polyhedron, shared by all R2 rays.
    # Every strip has two coplanar triangles per sector except at an axis pole.
    if kind == "sphere_mesh":
        strips = torch.cat((torch.arange(0, 1), torch.arange(1, len(mesh.F)//segments-1, 2),
                            torch.tensor([len(mesh.F)//segments-1])))
        ids = (strips[:, None]*segments + torch.arange(segments)).flatten().to(mesh.device)
        n = mesh.face_normal[ids]
        mesh.planes = torch.cat((n, (n*mesh.V[mesh.F[ids,0]]).sum(1,keepdim=True)), 1)
    else:
        lateral = mesh.face_normal[segments:2*segments]
        up = mesh.V.new_tensor([[1.,0.,0.],[-1.,0.,0.]])
        n = torch.cat((up, lateral))
        apothem = math.cos(math.pi/segments)
        outer = mesh.V.new_tensor([h-com,com]+[diameter/2*apothem]*segments)
        inner = mesh.V.new_tensor([h-com,com-b]+[(diameter/2-w)*apothem]*segments)
        mesh.planes = torch.cat((n,outer[:,None]),1)
        mesh.cavity = torch.cat((n,inner[:,None]),1)
    return mesh
