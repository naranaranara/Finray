"""Opt-in current bottle orientation; original State/history remain unchanged.

Cold starts use only fixed X and the supplied current geometry. Two well-spaced
reference-selected vectors about the centroid define an orthonormal frame.
There is no SVD, fit/projection solver, future target, or recurrent model cache.
"""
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
        raise ValueError('Finite 3x3 bottle orientation required')
    value = rotation.double()
    eye = torch.eye(3, dtype=value.dtype, device=value.device)
    if not torch.allclose(value.T @ value, eye, atol=2e-5, rtol=0) or not torch.allclose(torch.linalg.det(value), value.new_tensor(1.), atol=2e-5, rtol=0):
        raise ValueError('Bottle orientation must be a proper rotation')


@dataclass
class GripRotationState(State):
    object_rotation: object = None  # fixed world-reference vectors -> current world vectors

    def validate(self, n):
        super().validate(n)
        validate_rotation(self.object_rotation)
        if self.object_rotation.device != self.q.device:
            raise ValueError('Bottle orientation and nodal state devices must agree')
        return self

    def detached(self):
        return GripRotationState(self.q.detach(), self.velocity.detach(), self.acceleration.detach(),
            self.history, deepcopy(self.contact_history), self.object_rotation.detach())


def _frame(points, first, second):
    centered = points - points.mean(0)
    a, b = centered[first], centered[second]
    length = torch.linalg.vector_norm(a)
    if not torch.isfinite(length) or length <= 1e-12:
        raise ValueError('Nondegenerate bottle reference axis required')
    e1 = a / length
    transverse = b - torch.dot(b, e1) * e1
    height = torch.linalg.vector_norm(transverse)
    if not torch.isfinite(height) or height <= length * 1e-6:
        raise ValueError('Noncollinear bottle frame vectors required')
    e2 = transverse / height
    e3 = torch.linalg.cross(e1, e2)
    return torch.stack((e1, e2, e3), dim=1)


def geometry_rotation(problem, state):
    """Initialize from CURRENT coordinates, using indices chosen only from X."""
    mask = problem.body_id == 2
    if int(mask.sum()) < 3:
        raise ValueError('Bottle orientation requires at least three nodes')
    fixed, current = problem.X[mask].double(), state.q[mask].double()
    return cloud_rotation(fixed, current)


def cloud_rotation(fixed, current):
    """World rotation between two ordered rigid point clouds (translation invariant)."""
    if not torch.isfinite(fixed).all() or not torch.isfinite(current).all():
        raise ValueError('Finite reference/current bottle coordinates required')
    centered = fixed - fixed.mean(0)
    first = int(centered.square().sum(1).argmax())
    axis = centered[first]
    length = torch.linalg.vector_norm(axis)
    if length <= 1e-12:
        raise ValueError('Empty-extent bottle reference')
    axis = axis / length
    transverse = centered - (centered @ axis)[:, None] * axis
    second = int(transverse.square().sum(1).argmax())
    reference_frame = _frame(fixed, first, second)
    current_frame = _frame(current, first, second)
    result = current_frame @ reference_frame.T
    validate_rotation(result)
    return result


def current_rotation(problem, state):
    if isinstance(state, GripRotationState):
        validate_rotation(state.object_rotation)
        return state.object_rotation.double()
    return geometry_rotation(problem, state)


def object_increment(pose, problem, state, hand_rotation, position_scale, position_std,
                     *, reference_center=False):
    """Compose predicted rotation; reconstruct fixed X and return global delta.

    Rotation state/composition uses float64 to avoid accumulating orthogonality
    drift. Network features/parameters, nodal output and original history remain
    float32. Rotating omega before exponentiating also handles changing hand
    frames without repeatedly conjugating an already accumulated orientation.
    """
    if pose.shape != (6,) or not torch.isfinite(pose).all():
        raise ValueError('Finite six-component rigid readout required')
    previous = current_rotation(problem, state)
    world_omega = hand_rotation.double() @ pose[3:].double()
    rotation = rotation_from_vector(world_omega) @ previous
    mask = problem.body_id == 2
    fixed = problem.X[mask].double()
    # Opt-in total translation from fixed X; rotation remains incremental.
    center = fixed.mean(0) if reference_center else state.q[mask].double().mean(0)
    center = center + (pose[:3].double() * position_scale.double()) @ hand_rotation.double().T
    q = (fixed - fixed.mean(0)) @ rotation.T + center
    delta = (q.to(state.q.dtype) - state.q[mask]) / position_std
    return delta, rotation
