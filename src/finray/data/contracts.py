"""GRIP geometry, current state, known controls and frozen targets."""
from copy import deepcopy
from dataclasses import dataclass, fields
import math
import torch

SCHEMA_VERSION = 2


def finite(name, value):
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains nonfinite values")


def index_check(name, value, n, width):
    if value.dtype != torch.long or value.ndim != 2 or value.shape[1] != width:
        raise ValueError(f"{name} must be int64 [count,{width}]")
    if value.numel() and (value.min() < 0 or value.max() >= n):
        raise ValueError(f"{name} index out of range")


@dataclass
class ProblemSpec:
    simulation_id: str
    X: torch.Tensor  # fixed first-frame reference [N,3], metres
    mesh_edges: torch.Tensor
    faces: torch.Tensor
    body_id: torch.Tensor  # left finger=0, right finger=1, bottle=2
    world_radius: float
    units: str = 'SOFA_m_s'
    input_schema: str = 'finray_sofa_surface_v1'
    contact_context: object = None  # directed pairs and supervision radii

    def validate(self):
        if self.X.ndim != 2 or self.X.shape[1] != 3 or len(self.X) == 0:
            raise ValueError('X must be nonempty [N,3]')
        finite('X', self.X)
        n = len(self.X)
        index_check('mesh_edges', self.mesh_edges.T, n, 2)
        index_check('faces', self.faces, n, 3)
        if self.body_id.shape != (n,) or self.body_id.dtype != torch.long:
            raise ValueError('body_id must be int64 [N]')
        if set(torch.unique(self.body_id).tolist()) != {0, 1, 2}:
            raise ValueError('GRIP requires left/right/object body IDs 0,1,2')
        if (self.input_schema, self.units) != ('finray_sofa_surface_v1', 'SOFA_m_s'):
            raise ValueError('Expected Fin Ray surface data in SI units')
        if not math.isfinite(self.world_radius) or self.world_radius <= 0:
            raise ValueError('world_radius must be positive')
        for name, conn in [('mesh', self.mesh_edges.T), ('face', self.faces)]:
            if not (self.body_id[conn] == self.body_id[conn[:, :1]]).all():
                raise ValueError(f'{name} connects different bodies')
        ctx = self.contact_context
        if not isinstance(ctx, dict) or not ctx.get('directed_pairs'):
            raise ValueError('GRIP requires explicit directed body pairs')
        for name in ('candidate_radius', 'pgr_radius'):
            if name not in ctx or not math.isfinite(ctx[name]) or ctx[name] <= 0:
                raise ValueError('Positive contact geometry radii required')
        if ctx['pgr_radius'] > ctx['candidate_radius']:
            raise ValueError('Candidate radius must cover PGR supervision radius')
        return self


@dataclass
class State:
    q: torch.Tensor  # [N,3], current physical coordinates
    velocity: torch.Tensor  # [N,3]
    acceleration: torch.Tensor  # [N,3]
    history: str = "finite_difference"
    contact_history: object = None  # reserved serialization field; None for GRIP

    def validate(self, n):
        for key in ["q", "velocity", "acceleration"]:
            value = getattr(self, key)
            if value.shape != (n, 3):
                raise ValueError(f"{key} must be [N,3]")
            finite(key, value)
        if self.history != "finite_difference":
            raise ValueError("Unknown state history convention")
        return self

@dataclass
class StepCondition:
    graph_features: torch.Tensor  # recorded graph23 controls
    fixed_mask: torch.Tensor  # supplied conditions, never inferred from targets
    prescribed_u: torch.Tensor
    dt: float
    input_schema: str = 'finray_sofa_surface_v1'

@dataclass
class Targets:
    next_q: torch.Tensor
    node_mask: torch.Tensor


@dataclass
class PGRReferenceCache:
    anchor_q: torch.Tensor
    opponent_offset: torch.Tensor
    weight: torch.Tensor
    gap: torch.Tensor
    normal: torch.Tensor
    active_radius: torch.Tensor
    valid: torch.Tensor

    def to(self, device):
        """Move frozen supervision without converting its integer or float tensors."""
        return PGRReferenceCache(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def validate(self, n, batch_ids=None):
        if self.gap.ndim != 2 or self.gap.shape[0] != n:
            raise ValueError("pair gap must be [N,K]")
        k = self.gap.shape[1]
        if self.opponent_offset.shape != (n, k, 3) or self.weight.shape != (n, k, 3):
            raise ValueError("pair support must be [N,K,3]")
        ids = torch.arange(n, device=self.gap.device)[:, None, None] + self.opponent_offset
        support = self.valid[:, :, None] & (self.weight.abs() > 1.0e-7)
        if ((ids[support] < 0) | (ids[support] >= n)).any():
            raise ValueError("Pair points outside its problem")
        if batch_ids is not None:
            source_batch = batch_ids[:, None, None].expand_as(ids)
            if (source_batch[support] != batch_ids[ids[support]]).any():
                raise ValueError("Frozen pair crosses problem boundary")
        for name in ["anchor_q", "weight", "gap", "normal", "active_radius"]:
            value = getattr(self, name)
            finite(name, value)
            if value.requires_grad:
                raise ValueError("Reference cache must be frozen")
        return self


@dataclass
class Normalization:
    values: list  # original [mean_x,std_x,mean_y,std_y,mean_graph,std_graph]
    input_schema: str = "finray_sofa_surface_v1"

    def validate(self):
        if len(self.values) != 6:
            raise ValueError("Six original normalization tensors required")
        for i, v in enumerate(self.values):
            finite("normalization", v)
            if i % 2 and (v <= 0).any():
                raise ValueError("Normalization std must be positive")
        if self.values[0].shape != (9,) or self.values[1].shape != (9,):
            raise ValueError("State normalization must have 9 channels")
        return self

    def to(self, device, dtype=torch.float32):
        return Normalization([v.to(device=device, dtype=dtype) for v in self.values], self.input_schema).validate()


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


@dataclass
class Trajectory:
    problem: ProblemSpec
    initial: State
    conditions: list
    states: object = None  # labeled states only, [initial,...next states]
    targets: object = None
    references: object = None
    metadata: object = None

    @property
    def labeled(self):
        return self.targets is not None

    def validate(self):
        self.problem.validate()
        self.initial.validate(len(self.problem.X))
        if not self.conditions:
            raise ValueError("Empty trajectory")
        if self.labeled and (
            len(self.targets) != len(self.conditions)
            or len(self.references) != len(self.conditions)
            or len(self.states) != len(self.conditions) + 1
        ):
            raise ValueError("Labeled trajectory frame counts disagree")
        if not self.labeled and any(v is not None for v in [self.states, self.references]):
            raise ValueError(
                "Unlabeled conditions cannot contain intermediate FE states or caches"
            )
        return self
