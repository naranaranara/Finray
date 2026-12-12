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
