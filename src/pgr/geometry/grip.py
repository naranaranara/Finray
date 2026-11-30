"""GRIP world neighbors and frozen node-to-face supervision geometry.

Original neighbor ordering/caps, closest-point arithmetic and reference measure
are retained. No simulator, material law, friction or energy loss is imported.
"""
import math
import numpy as np
import torch
from scipy.spatial import cKDTree
from pgr.data.contracts import PGRReferenceCache


def _point_triangle_topk_weights(
    points: torch.Tensor,
    triangles: torch.Tensor,
    *,
    top_k: int,
    allowed_faces: torch.Tensor | None = None,
    chunk_size: int | None = None,
    eps: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact closest-triangle distances, ids, and barycentric weights."""

    if points.numel() == 0 or triangles.numel() == 0:
        return (
            points.new_empty((0, 0)),
            torch.empty((0, 0), dtype=torch.long, device=points.device),
            points.new_empty((0, 0, 3)),
        )
    selected_k = min(int(top_k), int(triangles.shape[0]))
    if chunk_size is None:
        # Bound closest-triangle temporaries without changing each query's math.
        target_candidate_pairs = 250_000
        chunk_size = max(
            1,
            min(
                int(points.shape[0]), target_candidate_pairs // max(int(triangles.shape[0]), 1),
            ),
        )
    else:
        chunk_size = max(int(chunk_size), 1)
    triangle = triangles.unsqueeze(0)
    a = triangle[:, :, 0, :]
    b = triangle[:, :, 1, :]
    c = triangle[:, :, 2, :]
    ab, ac, bc = b - a, c - a, c - b
    all_distance: list[torch.Tensor] = []
    all_face: list[torch.Tensor] = []
    all_weight: list[torch.Tensor] = []

    for start in range(0, int(points.shape[0]), int(chunk_size)):
        p = points[start : start + chunk_size].unsqueeze(1)
        ap, bp, cp = p - a, p - b, p - c
        d1 = (ab * ap).sum(dim=-1)
        d2 = (ac * ap).sum(dim=-1)
        d3 = (ab * bp).sum(dim=-1)
        d4 = (ac * bp).sum(dim=-1)
        d5 = (ab * cp).sum(dim=-1)
        d6 = (ac * cp).sum(dim=-1)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        denominator = va + vb + vc + float(eps)
        v_face = vb / denominator
        w_face = vc / denominator
        weights = torch.stack((1.0 - v_face - w_face, v_face, w_face), dim=-1)

        zeros = torch.zeros_like(d1)
        ones = torch.ones_like(d1)
        outside_a = (d1 <= 0.0) & (d2 <= 0.0)
        outside_b = (d3 >= 0.0) & (d4 <= d3)
        outside_c = (d6 >= 0.0) & (d5 <= d6)
        on_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        on_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        on_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        edge_ab = d1 / (d1 - d3 + float(eps))
        edge_ac = d2 / (d2 - d6 + float(eps))
        edge_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6) + float(eps))
        replacements = (
            (outside_a, torch.stack((ones, zeros, zeros), dim=-1)),
            (outside_b, torch.stack((zeros, ones, zeros), dim=-1)),
            (on_ab, torch.stack((1.0 - edge_ab, edge_ab, zeros), dim=-1)),
            (outside_c, torch.stack((zeros, zeros, ones), dim=-1)),
            (on_ac, torch.stack((1.0 - edge_ac, zeros, edge_ac), dim=-1)),
            (on_bc, torch.stack((zeros, 1.0 - edge_bc, edge_bc), dim=-1)),
        )
        assigned = torch.zeros_like(d1, dtype=torch.bool)
        for mask, replacement in replacements:
            unassigned_mask = mask & ~assigned
            weights = torch.where(unassigned_mask.unsqueeze(-1), replacement, weights)
            assigned = assigned | unassigned_mask
        closest = (weights.unsqueeze(-1) * triangle).sum(dim=2)
        distance_sq = ((p - closest) ** 2).sum(dim=-1).clamp_min(0.0)
        if allowed_faces is not None:
            allowed = allowed_faces[start : start + int(p.shape[0])].to(
                device=distance_sq.device, dtype=torch.bool,
            )
            if allowed.shape != distance_sq.shape:
                raise ValueError(
                    "allowed_faces must have shape [number of points, number of triangles]"
                )
            distance_sq = torch.where(
                allowed, distance_sq, torch.full_like(distance_sq, float("inf")),
            )
        best_distance_sq, best_face = torch.topk(
            distance_sq, k=selected_k, dim=1, largest=False, sorted=True,
        )
        gather = best_face.unsqueeze(-1).expand(-1, -1, 3)
        best_weight = torch.gather(weights, dim=1, index=gather)
        all_distance.append(torch.sqrt(best_distance_sq))
        all_face.append(best_face)
        all_weight.append(best_weight)
    return (
        torch.cat(all_distance, dim=0),
        torch.cat(all_face, dim=0),
        torch.cat(all_weight, dim=0),
    )


def canonical_barycentric(weights):
    """Repair only float roundoff at a triangle boundary, reject real errors.

The preserved float32 closest-point routine can produce e.g. -3e-8 from
1-v-w. Positive partition weights are required for normalized splatting.
Eight dtype epsilons bound the permitted repair; invalid geometry is not
silently projected to a simplex. Original PGR geometry/loss stays untouched.
"""
    if weights.ndim != 2 or weights.shape[1] != 3 or not weights.is_floating_point():
        raise ValueError('Barycentric weights must have shape [Q,3]')
    tolerance = 8 * torch.finfo(weights.dtype).eps
    if (not torch.isfinite(weights).all() or (weights < -tolerance).any()
            or (weights > 1 + tolerance).any() or ((weights.sum(-1) - 1).abs() > tolerance).any()):
        raise ValueError('Invalid barycentric weights beyond roundoff tolerance')
    corrected = weights.clamp_min(0)
    return corrected / corrected.sum(-1, keepdim=True)


def lumped_surface_area(reference_positions, triangles):
    if reference_positions.ndim != 2 or reference_positions.shape[1] != 3 or not len(reference_positions):
        raise ValueError('Nonempty reference surface required')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles) or triangles.dtype != torch.long:
        raise ValueError('Nonempty triangle support required')
    if triangles.device != reference_positions.device or triangles.min() < 0 or triangles.max() >= len(reference_positions):
        raise ValueError('Invalid reference triangle indices/device')
    if not torch.isfinite(reference_positions).all():
        raise ValueError('Nonfinite reference surface')
    xyz = reference_positions[triangles]
    area = .5 * torch.linalg.vector_norm(torch.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0], dim=-1), dim=-1)
    if (area <= 0).any() or not torch.isfinite(area).all():
        raise ValueError('Degenerate reference triangle')
    measure = reference_positions.new_zeros(len(reference_positions))
    measure.index_add_(0, triangles.reshape(-1), (area[:, None].expand(-1, 3) / 3).reshape(-1))
    if (measure <= 0).any():
        raise ValueError('Every node requires positive reference surface support')
    return measure


def reference_surface_area(problem):
    # Tensor versions invalidate the cache after normal in-place updates;
    # replacing tensors or moving devices also changes the signature.
    signature = tuple((id(v), v._version, v.device, v.dtype, tuple(v.shape))
                      for v in (problem.X, problem.faces))
    saved = getattr(problem, '_surface_measure_cache', None)
    if saved is None or saved[0] != signature:
        with torch.no_grad():
            measure = lumped_surface_area(problem.X, problem.faces)
        problem._surface_measure_cache = (signature, measure)
    return problem._surface_measure_cache[1]


def build_contact_edges(position, body_id, radius, batch_ids=None, max_neighbors=32, allowed_pairs=None):
    coords = position.detach().cpu().numpy().astype(np.float64)
    bodies = body_id.detach().cpu().numpy()
    batch = np.zeros(len(coords), dtype=np.int64) if batch_ids is None else batch_ids.detach().cpu().numpy()
    if coords.ndim != 2 or coords.shape[1] != 3 or not len(coords) or not np.isfinite(coords).all():
        raise ValueError('finite nonempty coordinates [N,3] required')
    if bodies.shape != (len(coords),) or batch.shape != bodies.shape or bodies.dtype != np.int64 or batch.dtype != np.int64:
        raise ValueError('body/batch labels must be int64 [N]')
    if np.any(bodies < 0) or np.any(batch < 0) or not np.isfinite(radius) or radius <= 0:
        raise ValueError('invalid labels/radius')
    if type(max_neighbors) is not int or max_neighbors < 1:
        raise ValueError('positive neighbor cap required')
    allowed = None
    if allowed_pairs is not None:
        allowed = set()
        for a,b in allowed_pairs:
            if a == b or a < 0 or b < 0:
                raise ValueError('self/invalid body pair')
            allowed.add(tuple(sorted((int(a),int(b)))))
        if not allowed:
            raise ValueError('empty allowed body pairs')
    pairs, degree = [], np.zeros(len(coords), dtype=np.int64)
    for case in np.unique(batch):
        nodes = np.flatnonzero(batch == case)
        labels = np.unique(bodies[nodes])
        if len(labels) < 2:
            raise ValueError('each case requires at least two bodies')
        # Each unordered body pair supplies both directed candidate lists.
        # Cap only after pooling candidates from all opponents of a source node.
        groups = [nodes[bodies[nodes] == label] for label in labels]
        trees = [cKDTree(coords[group]) for group in groups]
        left_nodes, right_nodes = [], []
        for i, left in enumerate(groups):
            for j in range(i+1, len(groups)):
                if allowed is not None and (labels[i], labels[j]) not in allowed:
                    continue
                matches = trees[i].sparse_distance_matrix(trees[j], float(radius), output_type='ndarray')
                if len(matches):
                    left_nodes.append(left[matches['i']])
                    right_nodes.append(groups[j][matches['j']])
        if not left_nodes:
            continue
        left = np.concatenate(left_nodes)
        right = np.concatenate(right_nodes)
        distance = np.linalg.norm(coords[right] - coords[left], axis=1)
        keep = distance <= radius
        left, right, distance = left[keep], right[keep], distance[keep]
        source = np.concatenate((left, right))
        target = np.concatenate((right, left))
        order = np.lexsort((target, np.tile(distance, 2), source, bodies[source]))
        source, target = source[order], target[order]
        # Source IDs can be interleaved across bodies and batches.
        if source.size:
            starts = np.r_[0, np.flatnonzero(source[1:] != source[:-1]) + 1]
            counts = np.diff(np.r_[starts, source.size])
            degree[source[starts]] = counts
            if counts.max() > max_neighbors:
                keep = np.arange(source.size) - np.repeat(starts, counts) < max_neighbors
                source, target = source[keep], target[keep]
            pairs.append(np.column_stack((source, target)))
    pair_array = np.concatenate(pairs) if pairs else np.empty((0,2), dtype=np.int64)
    edges = torch.as_tensor(pair_array.T.copy(),device=position.device)
    active,capped = degree > 0,degree > max_neighbors
    return edges,dict(edge_count=int(edges.shape[1]),eligible_edges=int(degree.sum()),
        dropped_edges=int(np.maximum(degree-max_neighbors,0).sum()),capped_nodes=int(capped.sum()),
        capped_fraction_all=float(capped.mean()),capped_fraction_active=float(capped[active].mean()) if active.any() else 0.,
        max_candidates=int(degree.max()))


@torch.no_grad()
def build_candidates(problem, state, dt=1., directed_pairs=None, radius=None):
    problem.validate()
    state.validate(len(problem.X))
    context = problem.contact_context
    pairs = context['directed_pairs'] if directed_pairs is None else directed_pairs
    radius = context['candidate_radius'] if radius is None else radius
    if not math.isfinite(radius) or radius <= 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError('Positive finite candidate radius and frame interval required')
    if not pairs or len(set(tuple(p) for p in pairs)) != len(pairs):
        raise ValueError('Nonempty unique directed body pairs required')
    q, body = state.q.detach(), problem.body_id
    mass = reference_surface_area(problem)
    sources, faces, weights, normals, distances, groups = [], [], [], [], [], []
    scale = float(torch.linalg.vector_norm(problem.X.amax(0)-problem.X.amin(0)))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Nondegenerate reference length required')
    for group, (a, b) in enumerate(pairs):
        if a == b or not (body == a).any() or not (body == b).any():
            raise ValueError('Invalid directed body pair')
        source = torch.nonzero(body == a).flatten()
        face = problem.faces[(body[problem.faces] == b).all(1)]
        if not len(face):
            raise ValueError('Opposing body has no surface support')
        tri = q[face]
        cross = torch.linalg.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        norm = torch.linalg.vector_norm(cross, dim=-1)
        if (norm <= torch.finfo(q.dtype).eps * scale * scale * 1e-4).any():
            raise ValueError('Degenerate current triangle in contact support')
        # Expanded global AABB is a conservative cull for the configured radius.
        lower, upper = tri.amin((0, 1))-radius, tri.amax((0, 1))+radius
        source = source[((q[source] >= lower) & (q[source] <= upper)).all(1)]
        if not len(source):
            continue
        # Scaling and float64 prevent a fixed epsilon from dominating mm-sized
        # triangle Gram determinants. This does not change the original helper.
        dist, nearest, bary = _point_triangle_topk_weights(
            q[source].double()/scale, tri.double()/scale, top_k=1, eps=1e-24)
        dist = dist[:, 0] * scale
        keep = dist <= radius
        nearest = nearest[keep, 0]
        source, dist = source[keep], dist[keep]
        if not len(source):
            continue
        sources.append(source)
        faces.append(face[nearest])
        weights.append(canonical_barycentric(bary[keep, 0].to(q.dtype)))
        normals.append((cross[nearest]/norm[nearest, None]).to(q.dtype))
        distances.append(dist.to(q.dtype))
        groups.append(torch.full_like(source, group))
    empty_i = torch.empty(0, dtype=torch.long, device=q.device)
    source = torch.cat(sources) if sources else empty_i
    face = torch.cat(faces) if faces else empty_i.reshape(0, 1).expand(0, 3)
    weight = torch.cat(weights) if weights else q.new_empty((0, 3))
    normal = torch.cat(normals) if normals else q.new_empty((0, 3))
    distance = torch.cat(distances) if distances else q.new_empty(0)
    group = torch.cat(groups) if groups else empty_i
    relative = q[source]-(q[face]*weight[:, :, None]).sum(1)
    velocity = state.velocity[source]-(state.velocity[face]*weight[:, :, None]).sum(1)
    feature = torch.cat((relative/radius, normal, velocity*dt/radius, distance[:, None]/radius), 1)
    return dict(source=source, faces=face, weights=weight, normal=normal,
                gap=(relative*normal).sum(-1), distance=distance, group=group,
                feature=feature, mass=mass, area=.5*mass[source])


@torch.no_grad()
def reference_cache(problem, state):
    """Frozen current-GT geometry, original PGR loss data layout and reductions."""
    pairs = problem.contact_context['directed_pairs']
    directed = [tuple(p) for p in pairs]+[(b, a) for a, b in pairs]
    contact = build_candidates(problem, state, directed_pairs=directed)
    n, k = len(state.q), len(directed)
    offset = torch.zeros((n, k, 3), device=state.q.device, dtype=torch.long)
    weight = state.q.new_zeros((n, k, 3))
    gap = state.q.new_zeros((n, k))
    normal = torch.zeros_like(weight)
    radius = torch.full_like(gap, problem.contact_context['pgr_radius'])
    valid = torch.zeros_like(gap, dtype=torch.bool)
    i, slot = contact['source'], contact['group']
    offset[i, slot] = contact['faces']-i[:, None]
    weight[i, slot], gap[i, slot], normal[i, slot] = contact['weights'], contact['gap'], contact['normal']
    valid[i, slot] = True
    return PGRReferenceCache(state.q.detach().clone(), offset, weight, gap, normal, radius, valid).validate(n)
