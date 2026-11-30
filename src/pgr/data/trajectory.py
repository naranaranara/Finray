"""Independent simulation trajectories and explicit device transfer."""
from dataclasses import dataclass, fields
import torch
from pgr.data.contracts import ProblemSpec, State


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


def to_device(value, device, dtype=torch.float32):
    if torch.is_tensor(value):
        return value.to(
            device=device, dtype=dtype if value.is_floating_point() else value.dtype
        )
    if isinstance(value, list):
        return [to_device(x, device, dtype) for x in value]
    if isinstance(value, tuple):
        return tuple(to_device(x, device, dtype) for x in value)
    if isinstance(value, dict):
        return {k: to_device(v, device, dtype) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        return type(value)(
            **{f.name: to_device(getattr(value, f.name), device, dtype) for f in fields(value)}
        )
    return value

