import math
import numbers
import torch


def _coordinates(value, name, like=None, fixed=False):
    if (not isinstance(value, torch.Tensor) or value.ndim != 2
            or value.shape[1] != 3 or len(value) == 0
            or value.dtype not in (torch.float32, torch.float64)):
        raise ValueError(f'{name} must be a nonempty float32/float64 [N,3] tensor')
    if like is not None and (value.shape != like.shape or value.dtype != like.dtype
                             or value.device != like.device):
        raise ValueError(f'{name} must match coordinate shape/dtype/device')
    if not torch.isfinite(value).all() or (fixed and value.requires_grad):
        raise ValueError(f'{name} must be finite' + (' and fixed' if fixed else ''))


def tetrahedral_lumped_masses(reference_positions, tetrahedra, density_kg_m3):
    X, t = reference_positions, tetrahedra
    _coordinates(X, 'reference_positions', fixed=True)
    if (not isinstance(t, torch.Tensor) or t.dtype != torch.int64
            or t.device != X.device or t.ndim != 2 or t.shape[1] != 4 or len(t) == 0):
        raise ValueError('Nonempty int64 tetrahedra [T,4] on coordinate device required')
    if (t < 0).any() or (t >= len(X)).any():
        raise ValueError('Tetrahedron index outside coordinate array')
    ordered = t.sort(dim=1).values
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError('Four distinct nodes required per tetrahedron')
    if len(torch.unique(ordered, dim=0)) != len(t):
        raise ValueError('Duplicate tetrahedra would double-count mass')
    if torch.unique(t).numel() != len(X):
        raise ValueError('Every node must belong to the volume mesh')
    if isinstance(density_kg_m3, torch.Tensor):
        rho = density_kg_m3
        if rho.dtype != X.dtype or rho.device != X.device or rho.requires_grad:
            raise ValueError('Density must be fixed with coordinate dtype/device')
    else:
        rho = torch.as_tensor(density_kg_m3, dtype=X.dtype, device=X.device)
    if (rho.ndim != 0 and rho.shape != (len(t),)) or not torch.isfinite(rho).all() or (rho <= 0).any():
        raise ValueError('Density must be a positive finite scalar or [T]')
    vertices = X[t]
    volume = torch.linalg.det(vertices[:, 1:] - vertices[:, :1]) / 6
    if not torch.isfinite(volume).all() or (volume <= 0).any():
        raise ValueError('Reference tetrahedra must have positive finite volume')
    quarter_mass = rho * volume / 4
    mass = X.new_zeros(len(X)).index_add(0, t.reshape(-1), quarter_mass[:, None].expand(-1, 4).reshape(-1))
    if not torch.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError('Nodal masses must be positive and finite')
    return mass


def inertia_energy(predicted_positions, previous_positions, previous_velocities,
                   nodal_masses_kg, dt_s):
    q = predicted_positions
    _coordinates(q, 'predicted_positions')
    _coordinates(previous_positions, 'previous_positions', q, fixed=True)
    _coordinates(previous_velocities, 'previous_velocities', q, fixed=True)
    m = nodal_masses_kg
    if (not isinstance(m, torch.Tensor) or m.shape != (len(q),)
            or m.dtype != q.dtype or m.device != q.device or m.requires_grad
            or not torch.isfinite(m).all() or (m <= 0).any()):
        raise ValueError('Nodal masses must be fixed positive finite [N], matching dtype/device')
    if isinstance(dt_s, bool) or not isinstance(dt_s, numbers.Real) or not math.isfinite(dt_s) or dt_s <= 0:
        raise ValueError('dt_s must be a positive finite Python scalar in seconds')
    residual_velocity = (q - previous_positions) / dt_s - previous_velocities
    energy = .5 * (m[:, None] * residual_velocity.square()).sum()
    if not torch.isfinite(energy):
        raise ValueError('Nonfinite inertia energy')
    return energy


if __name__ == '__main__':
    from pgr.physics.corotated import qr_internal_force
    X = .01 * torch.tensor([[0., 0., 0.], [1., 0., 0.],
                           [0., 1., 0.], [0., 0., 1.]], dtype=torch.float64)
    t = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    mass = tetrahedral_lumped_masses(X, t, 1140.)
    q = X.clone(); q[1, 0] *= 1.1; q.requires_grad_()
    inertia = inertia_energy(q, X, torch.zeros_like(X), mass, .01)
    internal = qr_internal_force(X, q, t, 526001.8999994487, .4499997243341291)
    inertia_gradient = torch.autograd.grad(inertia, q, create_graph=True)[0]
    # Diagnostic force balance only; no squared-residual loss or optimizer.
    residual = inertia_gradient - internal
    print(f'Mass: {mass.sum().item():.9g} kg')
    print(f'Inertia: {inertia.item():.9g} J')
    print('Inertia gradient minus QR internal force [N] (no external/contact force):')
    print(residual.detach())
    print('d residual[1,x] / d q [N/m]:')
    print(torch.autograd.grad(residual[1, 0], q)[0])
