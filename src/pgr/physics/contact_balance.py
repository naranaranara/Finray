from dataclasses import dataclass
import math
import numbers

import torch


@dataclass(frozen=True)
class DeformableStep:
    X: torch.Tensor                       # [N,3] fixed reference, m
    tetrahedra: torch.Tensor              # [T,4], original ordered QR topology
    q_previous: torch.Tensor              # [N,3] fixed previous positions, m
    velocity_previous: torch.Tensor       # [N,3] fixed previous velocities, m/s
    fixed_mask: torch.Tensor              # bool [N,3]
    prescribed_u: torch.Tensor            # [N,3] fixed next displacement from X
    density_kg_m3: object                  # fixed positive scalar or [T]
    young_pa: object                      # fixed positive scalar or [T]
    poisson: object                       # fixed scalar or [T]
    external_force_n: torch.Tensor        # [N,3] fixed loads EXCLUDING gravity/contact


@dataclass(frozen=True)
class SphereStep:
    center_previous: torch.Tensor         # [3] m
    rotation_previous: torch.Tensor       # [3,3] SO(3), local -> world
    velocity_previous: torch.Tensor       # [3] m/s, world
    omega_previous: torch.Tensor          # [3] rad/s, world
    mass_kg: float                        # positive, fixed
    radius_m: float                       # uniform solid sphere: I=2/5 m r^2
    external_force_n: torch.Tensor        # [3], excluding gravity/contact
    external_torque_nm: torch.Tensor      # [3], excluding contact


def _scalar(x, name):
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be a positive finite fixed Python scalar')
    return float(x)


def _tensor(x, shape, like, name, fixed=False):
    if (not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype != like.dtype
            or x.device != like.device or not torch.isfinite(x).all()
            or (fixed and x.requires_grad)):
        raise ValueError(f'{name} must be finite {shape}, matching dtype/device' + (' and fixed' if fixed else ''))


def _rotation(R, like, name, fixed=False):
    _tensor(R, (3, 3), like, name, fixed)
    tol = 2e-5 if like.dtype == torch.float32 else 1e-9
    if (not torch.allclose(R.T @ R, torch.eye(3, dtype=R.dtype, device=R.device), atol=tol, rtol=0)
            or not torch.isclose(torch.linalg.det(R), R.new_tensor(1.), atol=tol, rtol=0)):
        raise ValueError(f'{name} must be a proper rotation, not an unconstrained matrix')
