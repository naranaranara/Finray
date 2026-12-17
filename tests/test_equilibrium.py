"""Two opposed contacts preserve internal squeeze while balancing gravity."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finray.contact.projection import project_loads, sphere_projection


class ProjectionTest(unittest.TestCase):
    def test_opposed_contacts(self):
        arms = torch.tensor([[0., 0., 1.], [0., 0., -1.]], dtype=torch.float64)
        raw = torch.tensor([[.006, .003, .02], [-.003, .005, -.02]], dtype=torch.float64)
        weight = torch.tensor([-.015, 0., 0.], dtype=torch.float64)
        for project in (project_loads, sphere_projection):
            out = project(raw, arms, weight)
            torch.testing.assert_close(out.sum(0), weight, rtol=0., atol=1e-12)
            torch.testing.assert_close(torch.linalg.cross(arms, out).sum(0),
                                       torch.zeros_like(weight), rtol=0., atol=1e-12)
            torch.testing.assert_close(out[:, 2], raw[:, 2])
