"""Simulation trajectory and frame-count checks."""
from dataclasses import dataclass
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
