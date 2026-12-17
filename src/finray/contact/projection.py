"""Force and moment balance for two supporting fingers."""
import torch

CUTOFF = 0.2

def skew(n):
    z = n.new_zeros(())
    return torch.stack((torch.stack((z, -n[2], n[1])), torch.stack((n[2], z, -n[0])),
                        torch.stack((-n[1], n[0], z))))

class TruncatedInverse(torch.autograd.Function):
    """Filtered symmetric inverse with a finite derivative at repeated eigenvalues."""

    @staticmethod
    def forward(ctx, matrix):
        values, basis = torch.linalg.eigh(matrix)
        keep = values.abs() >= CUTOFF * values.abs().amax()
        inv = torch.where(keep, values.reciprocal(), 0.)
        ctx.save_for_backward(values, basis, keep, inv)
        return (basis * inv) @ basis.T

    @staticmethod
    def backward(ctx, upstream):
        values, basis, keep, inv = ctx.saved_tensors
        # Divided differences of the spectral filter, on a fixed cutoff branch.
        mixed = keep[:, None] != keep[None, :]
        gap = torch.where(mixed, values[:, None] - values[None, :], 1.)
        slope = torch.where(mixed, (inv[:, None] - inv[None, :]) / gap, -inv[:, None] * inv[None, :])
        return basis @ (slope * (basis.T @ ((upstream + upstream.T) * .5) @ basis)) @ basis.T


def project_loads(raw, arms, weight):
    """Orthogonal load correction, including incompatible external wrenches."""
    left, right = arms.double().unbind()
    load = raw.double()
    eye = torch.eye(3, device=load.device, dtype=load.dtype)
    a = torch.cat((torch.cat((eye, eye), 1), torch.cat((skew(left), skew(right)), 1)))
    zero = torch.zeros_like(a)
    block = torch.cat((torch.cat((zero, a), 1), torch.cat((a.T, zero), 1)))
    residual = torch.cat((weight, weight.new_zeros(3))) - a @ load.flatten()
    return load + (TruncatedInverse.apply(block)[6:, :6] @ residual).view(2, 3)


def sphere_projection(raw, normals, weight):
    # Closed-form opposing-contact branch from the published sphere decoder.
    left, right = normals.double().unbind()
    if torch.dot(left, right) > 0:
        return project_loads(raw, normals, weight)
    chord = left - right
    length = chord.norm()
    axis = chord / length
    moment_arm = .5 * (left + right)
    v = torch.linalg.cross(moment_arm, axis)
    null_component = torch.dot(v, weight) / (1. + torch.dot(v, v))
    resultant = weight - v * null_component
    moment = -axis * null_component
    load = raw.double()
    half_diff = (torch.linalg.cross(axis, torch.linalg.cross(moment_arm, resultant) - moment) / length
                 + .5 * axis * torch.dot(axis, load[0] - load[1]))
    return torch.stack((.5 * resultant + half_diff, .5 * resultant - half_diff))
