import torch


def _material(value, name, like, elements):
    if isinstance(value, torch.Tensor):
        if value.dtype != like.dtype or value.device != like.device:
            raise ValueError(f'{name} must match coordinate dtype/device')
        if value.requires_grad:
            raise ValueError(f'{name} is a fixed material input')
        result = value
    else:
        result = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if result.ndim != 0 and result.shape != (elements,):
        raise ValueError(f'{name} must be a scalar or [number_of_tetrahedra]')
    if not torch.isfinite(result).all():
        raise ValueError(f'{name} must be finite')
    return result


def _qr_frame(vertices):
    """World-to-local axes from ordered edges 0->1 and 0->2, as SOFA large."""
    edge = vertices[:, 1] - vertices[:, 0]
    length = torch.linalg.vector_norm(edge, dim=1, keepdim=True)
    if not torch.isfinite(length).all() or (length <= 0).any():
        raise ValueError('QR first edge must have positive finite length')
    ex = edge / length
    normal = torch.linalg.cross(ex, vertices[:, 2] - vertices[:, 0], dim=1)
    area = torch.linalg.vector_norm(normal, dim=1, keepdim=True)
    if not torch.isfinite(area).all() or (area <= 0).any():
        raise ValueError('QR first two edges must span a finite nonzero area')
    ez = normal / area
    ey = torch.linalg.cross(ez, ex, dim=1)
    return torch.stack((ex, ey, ez), dim=1)


def qr_internal_force(reference_positions, predicted_positions, tetrahedra,
                      young_modulus, poisson_ratio):
    X, q = reference_positions, predicted_positions
    if not isinstance(X, torch.Tensor) or not isinstance(q, torch.Tensor):
        raise ValueError('Coordinates must be torch tensors in metres')
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 4 or q.shape != X.shape:
        raise ValueError('Matching coordinate shapes [N,3], N >= 4 required')
    if X.dtype not in (torch.float32, torch.float64):
        raise ValueError('Use float32 or float64 coordinates')
    if q.dtype != X.dtype or q.device != X.device:
        raise ValueError('Coordinate dtype/device mismatch')
    if X.requires_grad:
        raise ValueError('Reference X must be fixed, without gradients')
    if not torch.isfinite(X).all() or not torch.isfinite(q).all():
        raise ValueError('Coordinates must be finite')
    if (not isinstance(tetrahedra, torch.Tensor)
            or tetrahedra.dtype != torch.int64 or tetrahedra.device != X.device
            or tetrahedra.ndim != 2 or tetrahedra.shape[1] != 4
            or len(tetrahedra) == 0):
        raise ValueError('Nonempty int64 tetrahedra [T,4] on coordinate device required')
    if (tetrahedra < 0).any() or (tetrahedra >= len(X)).any():
        raise ValueError('Tetrahedron index outside coordinate array')
    ordered = tetrahedra.sort(dim=1).values
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError('Four distinct nodes required in each tetrahedron')
    if len(torch.unique(ordered, dim=0)) != len(tetrahedra):
        raise ValueError('Duplicate tetrahedra would double-count forces')
    if torch.unique(tetrahedra).numel() != len(X):
        raise ValueError('All coordinate nodes must belong to the volume mesh')

    # 1. Fixed material: Lame constants [Pa].
    E = _material(young_modulus, 'young_modulus', X, len(tetrahedra))
    nu = _material(poisson_ratio, 'poisson_ratio', X, len(tetrahedra))
    if (E <= 0).any() or (nu <= -1).any() or (nu >= .5).any():
        raise ValueError('Require E > 0 and -1 < nu < 0.5')
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))

    # 2. Fixed reference volume and current validity; no inversion clamping.
    rest, current = X[tetrahedra], q[tetrahedra]
    Dm = (rest[:, 1:] - rest[:, :1]).transpose(1, 2)
    Ds = (current[:, 1:] - current[:, :1]).transpose(1, 2)
    det_m, det_s = torch.linalg.det(Dm), torch.linalg.det(Ds)
    if not torch.isfinite(det_m).all() or (det_m <= 0).any():
        raise ValueError('Reference tetrahedra must have positive finite volume')
    if not torch.isfinite(det_s).all() or (det_s <= 0).any():
        raise ValueError('Current tetrahedra are degenerate or inverted')
    volume = det_m / 6  # [m^3], always from fixed X.

    # 3. Local coordinates relative to node 0, in each configuration's QR frame.
    # The triangular mask makes the analytically zero coordinates exact,
    # matching SOFA's six nonzero displacement entries in accumulateForceLarge.
    R0, R = _qr_frame(rest), _qr_frame(current)
    mask = X.new_tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
    rest_local = ((rest - rest[:, :1]) @ R0.transpose(1, 2)) * mask
    current_local = ((current - current[:, :1]) @ R.transpose(1, 2)) * mask
    u_local = current_local - rest_local

    # 4. Constant shape gradients in the REST local frame (no updated B).
    # Rows 1..3 of grad_N are rows of inverse(Dm_local); row 0 closes the sum.
    local_edges = rest_local[:, 1:].transpose(1, 2)
    inverse = torch.linalg.inv(local_edges)
    grad_N = torch.cat((-inverse.sum(1, keepdim=True), inverse), dim=1)
    grad_u = u_local.transpose(1, 2) @ grad_N
    strain = .5 * (grad_u + grad_u.transpose(1, 2))
    trace = strain.diagonal(dim1=1, dim2=2).sum(1)
    mu, lam = mu.expand(len(tetrahedra)), lam.expand(len(tetrahedra))
    stress = (2 * mu[:, None, None] * strain
              + (lam * trace)[:, None, None] * torch.eye(3, dtype=X.dtype, device=X.device))

    # 5. Frozen-frame force formula, then rotate and accumulate shared nodes.
    # DO NOT detach R: derivatives OF THIS FORCE must include its dependence
    # on q, unlike the frame held fixed when deriving the elastic force itself.
    force_local = -volume[:, None, None] * (grad_N @ stress.transpose(1, 2))
    force_world = force_local @ R
    force = torch.zeros_like(q).index_add(0, tetrahedra.reshape(-1), force_world.reshape(-1, 3))
    if not torch.isfinite(force).all():
        raise ValueError('Nonfinite QR internal force')
    return force


def qr_frozen_linearized_force(reference_positions, linearization_positions,
                               displacement, tetrahedra, young_modulus, poisson_ratio):
    """Return f_QR(q0) - K0*d with SOFA's positive frozen-start QR stiffness.

    q0 is fixed. d is an arbitrary vector field, NOT triangular-masked QR
    coordinates and NOT the autograd Jacobian of qr_internal_force. Gradients
    flow through d; the original nonlinear QR force remains unchanged.
    """
    X, q0, d, t = reference_positions, linearization_positions, displacement, tetrahedra
    if not isinstance(q0, torch.Tensor) or q0.requires_grad:
        raise ValueError('linearization_positions must be fixed')
    force0 = qr_internal_force(X, q0, t, young_modulus, poisson_ratio)
    if (not isinstance(d, torch.Tensor) or d.shape != X.shape or d.dtype != X.dtype
            or d.device != X.device or not torch.isfinite(d).all()):
        raise ValueError('displacement must be finite [N,3] matching the reference')
    rest = X[t]
    R0, R = _qr_frame(rest), _qr_frame(q0[t])
    mask = X.new_tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
    local = ((rest-rest[:, :1]) @ R0.transpose(1, 2))*mask
    inverse = torch.linalg.inv(local[:, 1:].transpose(1, 2))
    grad = torch.cat((-inverse.sum(1, keepdim=True), inverse), dim=1)
    volume = torch.linalg.det((rest[:, 1:]-rest[:, :1]).transpose(1, 2))/6
    E = _material(young_modulus, 'young_modulus', X, len(t))
    nu = _material(poisson_ratio, 'poisson_ratio', X, len(t))
    mu = (E/(2*(1+nu))).expand(len(t))
    lam = (E*nu/((1+nu)*(1-2*nu))).expand(len(t))
    local_d = d[t] @ R.transpose(1, 2)
    gradient = local_d.transpose(1, 2) @ grad
    strain = .5*(gradient+gradient.transpose(1, 2))
    trace = strain.diagonal(dim1=1, dim2=2).sum(1)
    stress = (2*mu[:, None, None]*strain
              + (lam*trace)[:, None, None]*torch.eye(3, dtype=X.dtype, device=X.device))
    element_action = (volume[:, None, None]*(grad @ stress.transpose(1, 2))) @ R
    action = torch.zeros_like(d).index_add(0, t.reshape(-1), element_action.reshape(-1, 3))
    result = force0-action
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite frozen QR linearized force')
    return result


if __name__ == '__main__':
    # Standalone teaching example: one 10 mm tetrahedron, 10% axial stretch.
    X = .01 * torch.tensor([[0., 0., 0.], [1., 0., 0.],
                           [0., 1., 0.], [0., 0., 1.]], dtype=torch.float64)
    tetrahedra = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    q = X.clone()
    q[1, 0] *= 1.1
    q.requires_grad_()
    force = qr_internal_force(X, q, tetrahedra, 526001.8999994487, .4499997243341291)
    print('QR elastic internal force [N]:')
    print(force.detach())
    # A single force component probe demonstrates the Jacobian connection;
    # this is not a proposed training loss and performs no optimizer update.
    derivative = torch.autograd.grad(force[1, 0], q)[0]
    print('d f[1,x] / d q [N/m]:')
    print(derivative)
