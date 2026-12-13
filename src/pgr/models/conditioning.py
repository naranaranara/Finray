"""Condition normalized GNN features on the grasp and commanded lift."""
from torch import nn


class LiftFiLM(nn.Module):
    def __init__(self, norm, width):
        super().__init__()
        self.norm = norm
        self.affine = nn.Linear(3, 2 * width)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)
        self.lift_inputs = None

    def forward(self, nodes):
        scale, shift = self.affine(self.lift_inputs).chunk(2, dim=-1)
        return self.norm(nodes) * (1 + scale) + shift
