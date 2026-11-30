"""Closest-point queries for SOFA contact geometry evaluation."""

import numpy as np


def _array(value, shape, name, *, finite=True):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or (finite and not np.isfinite(a).all()):
        raise ValueError(name+' must be a finite array with shape '+str(shape))
    return a


def _sum_xyz(vectors):
    x, y, z = vectors.T
    return (x + y) + z


def _squared_length(vectors):
    return _sum_xyz(np.square(vectors))


def closest_points_on_triangles(point, triangles):
    """Independent plane-projection plus edge-segment distance calculation.

    Returns one closest point per triangle, including edge/vertex regions.
    No additive dimensional epsilon is inserted into barycentric denominators.
    Degenerate triangles fall back to edges; mesh validity is checked separately.
    """
    p = _array(point, (3,), 'query point')
    tri = np.asarray(triangles, dtype=np.float64)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri) or not np.isfinite(tri).all():
        raise ValueError('Finite nonempty triangle coordinates required')
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b-a, c-a
    normal = np.cross(ab, ac)
    area2 = np.einsum('ij,ij->i', normal, normal)
    nondegenerate = area2 > 0
    height_factor = np.divide(np.einsum('ij,ij->i', p-a, normal), area2,
                              out=np.zeros(len(tri)), where=nondegenerate)
    plane = p-height_factor[:, None]*normal
    # Barycentric coordinates from oriented cross products in the same plane.
    v = np.divide(np.einsum('ij,ij->i', np.cross(plane-a, ac), normal), area2,
                  out=np.zeros(len(tri)), where=nondegenerate)
    w = np.divide(np.einsum('ij,ij->i', np.cross(ab, plane-a), normal), area2,
                  out=np.zeros(len(tri)), where=nondegenerate)
    inside = nondegenerate & (v >= 0) & (w >= 0) & (v+w <= 1)
    points = plane
    best_squared = np.where(inside, _squared_length(points-p), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end-start
        length2 = _squared_length(edge)
        s = np.divide(_sum_xyz((p-start)*edge), length2,
                      out=np.zeros(len(tri)), where=length2 > 0).clip(0, 1)
        q = start+s[:, None]*edge
        squared = _squared_length(q-p)
        # Keep the first candidate on a tie, including the first NaN on overflow.
        closer = (squared < best_squared) | (np.isnan(squared) & ~np.isnan(best_squared))
        np.copyto(best_squared, squared, where=closer)
        np.copyto(points, q, where=closer[:, None])
    return np.linalg.norm(points-p, axis=1), points
