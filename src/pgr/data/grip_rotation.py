"""Rigid-object rotation state for the Fin Ray dataset."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from pgr.data.contracts import State


def rotation_from_vector(omega):
    """SO(3) exponential with a differentiable identity, no axis normalization."""
    if omega.shape != (3,) or not torch.isfinite(omega).all():
        raise ValueError('A finite three-component rotation vector is required')
    x, y, z = omega.unbind()
    zero = x * 0
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    return torch.matrix_exp(skew)


def validate_rotation(rotation):
    if rotation is None or rotation.shape != (3, 3) or not torch.isfinite(rotation).all():
        raise ValueError('Finite 3x3 object orientation required')
    value = rotation.double()
    eye = torch.eye(3, dtype=value.dtype, device=value.device)
    if not torch.allclose(value.T @ value, eye, atol=2e-5, rtol=0) or not torch.allclose(torch.linalg.det(value), value.new_tensor(1.), atol=2e-5, rtol=0):
        raise ValueError('Object orientation must be a proper rotation')


@dataclass
class GripRotationState(State):
    object_rotation: object = None  # fixed world-reference vectors -> current world vectors

    def validate(self, n):
        super().validate(n)
        validate_rotation(self.object_rotation)
        if self.object_rotation.device != self.q.device:
            raise ValueError('Object orientation and nodal state devices must agree')
        return self

    def detached(self):
        return GripRotationState(self.q.detach(), self.velocity.detach(), self.acceleration.detach(),
            self.history, deepcopy(self.contact_history), self.object_rotation.detach())
