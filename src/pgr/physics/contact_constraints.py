from dataclasses import dataclass
import math
import numbers

import torch


@dataclass(frozen=True)
class ContactResiduals:
    normal: torch.Tensor
    friction: torch.Tensor

    def squared_per_contact(self):
        value = self.normal.square() + self.friction.square().sum(dim=1)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite squared contact residual; check input scales')
        return value

    def mean_squared(self):
        value = self.squared_per_contact()
        return value.mean() if value.numel() else value.sum()


def _scale(value, name):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be a positive finite fixed Python scalar')
    return float(value)


def contact_friction_residuals(gap_m, normal_force_n, tangent_force_n,
                               tangent_velocity_m_s, friction_coefficient, *,
                               gap_scale_m, force_scale_n, velocity_scale_m_s):
    g = gap_m
    if (not isinstance(g, torch.Tensor) or g.ndim != 1
            or g.dtype not in (torch.float32, torch.float64)):
        raise ValueError('gap_m must be a float32/float64 [C] tensor')
    count = len(g)
    for name, value, shape in (
        ('gap_m', g, (count,)),
        ('normal_force_n', normal_force_n, (count,)),
        ('tangent_force_n', tangent_force_n, (count, 2)),
        ('tangent_velocity_m_s', tangent_velocity_m_s, (count, 2)),
    ):
        if (not isinstance(value, torch.Tensor) or value.shape != shape
                or value.dtype != g.dtype or value.device != g.device
                or not torch.isfinite(value).all()):
            raise ValueError(f'{name} must be finite {shape} with gap dtype/device')
    mu = friction_coefficient
    if isinstance(mu, torch.Tensor):
        if (mu.dtype != g.dtype or mu.device != g.device or mu.requires_grad
                or (mu.ndim != 0 and mu.shape != (count,))):
            raise ValueError('friction_coefficient must be fixed []/[C] with gap dtype/device')
    else:
        if isinstance(mu, bool) or not isinstance(mu, numbers.Real):
            raise ValueError('friction_coefficient must be a scalar or tensor')
        mu = g.new_tensor(float(mu))
    if not torch.isfinite(mu).all() or (mu < 0).any():
        raise ValueError('friction_coefficient must be finite and nonnegative')
    G = _scale(gap_scale_m, 'gap_scale_m')
    F = _scale(force_scale_n, 'force_scale_n')
    V = _scale(velocity_scale_m_s, 'velocity_scale_m_s')
    a, b, u = normal_force_n / F, tangent_force_n / F, tangent_velocity_m_s / V
    normalized_gap = g / G
    radius = mu * a.clamp_min(0)
    trial = b - u
    length = torch.linalg.vector_norm(trial, dim=1)
    for value in (a, b, u, normalized_gap, radius, trial, length):
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite normalized contact input; check input scales')
    outside = length > radius
    denominator = torch.where(outside, length, torch.ones_like(length))
    factor = torch.where(outside, radius / denominator, torch.ones_like(length))
    projected = trial * factor[:, None]
    projected = torch.where((radius > 0)[:, None], projected, torch.zeros_like(projected))
    normal = torch.minimum(normalized_gap, a)
    friction = b - projected
    if not torch.isfinite(normal).all() or not torch.isfinite(friction).all():
        raise ValueError('Nonfinite contact residual')
    return ContactResiduals(normal=normal, friction=friction)


if __name__ == '__main__':
    g = torch.tensor([.001, 0., 0., -.001], dtype=torch.float64, requires_grad=True)
    fn = torch.tensor([0., 2., 2., 0.], dtype=torch.float64, requires_grad=True)
    ft = torch.tensor([[0., 0.], [.2, 0.], [-1., 0.], [0., 0.]],
                      dtype=torch.float64, requires_grad=True)
    vt = torch.tensor([[.1, 0.], [0., 0.], [.1, 0.], [0., 0.]],
                      dtype=torch.float64, requires_grad=True)
    result = contact_friction_residuals(g, fn, ft, vt, .5,
                                      gap_scale_m=.001, force_scale_n=1., velocity_scale_m_s=.1)
    print('separated / sticking / sliding / penetrating:', result.squared_per_contact().detach().tolist())
    gradients = torch.autograd.grad(result.mean_squared(), (g, fn, ft, vt))
    print('finite backward:', all(bool(torch.isfinite(v).all()) for v in gradients))
