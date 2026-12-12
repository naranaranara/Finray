"""Independent checks of the two energy laws, root derivatives and local graph."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import contact_energy as ce


class ContactEnergyTest(unittest.TestCase):
    def test_piecewise_laws(self):
        d = torch.tensor([.28, .6], dtype=torch.double)
        z = torch.linspace(-1, 1, 81, dtype=torch.double)[:, None]
        co = d.new_tensor([[.004, 28, 33, .42], [-.002, 31, 25, .3]])
        a, b, u, l = co.T
        h = (d + z - a).relu()
        expected = b*h + (u-b)*(h-l).relu()
        torch.testing.assert_close(ce.axial_force("sphere", ce.branches("sphere", d, co), z), expected)
        co = d.new_tensor([[25., .2, -.03, 35.], [21., -2., .04, 65.]])
        a, b, u, l = co.T
        expected = (a*(d+z) + b + l*(z-u).relu()).relu()
        torch.testing.assert_close(ce.axial_force("cup", ce.branches("cup", d, co), z), expected)

    def test_balance_and_gradient(self):
        for kind, values in (
            ("sphere", [[.004, 28, 33, .42], [-.002, 31, 25, .3]]),
            ("cup", [[25., .2, -.03, 35.], [21., -2., .04, 65.]]),
        ):
            def solve(d, coefficients, residual):
                law = ce.branches(kind, d, coefficients)
                z, status = ce.balance(kind, law, residual)
                self.assertEqual(status, "balanced")
                f = ce.axial_force(kind, law, torch.stack((-z, z)))
                self.assertLess(float((f[1]-f[0]+residual).abs()), 1e-9)
                return torch.cat((z[None], f))

            inputs = tuple(torch.tensor(a, dtype=torch.double, requires_grad=True)
                           for a in ([.28, .6], values, .21))
            self.assertTrue(torch.autograd.gradcheck(solve, inputs))

    def test_reject_unilateral_and_outside_bracket(self):
        co = torch.tensor([[0., 30, 30, .1]]*2, dtype=torch.double)
        for depths in ([-.05, -.05], [3., .05]):
            law = ce.branches("sphere", co.new_tensor(depths), co)
            shift, status = ce.balance("sphere", law, co.new_zeros(()))
            self.assertEqual(status, "no_bracket")
            self.assertEqual(shift.item(), 0)

    def test_observed_edges_and_permutation(self):
        faces = np.array([[0, 1, 2], [1, 2, 3], [1, 3, 4]])
        edges = ce.surface_edges(faces, torch.tensor([3, 1, 0]), 5)
        self.assertEqual(set(map(tuple, edges.T.tolist())), {(1, 0), (0, 1), (1, 2), (2, 1)})
        a = torch.zeros(3, 3)
        a[edges[0], edges[1]] = 1
        a /= a.sum(1, keepdim=True)
        x = torch.randn(3, 11)
        p = torch.tensor([2, 0, 1])
        for graph in (False, True):
            model = ce.SurfaceEnergy("cup", graph)
            torch.testing.assert_close(model(x, a), model(x[p], a[p][:, p]), atol=5e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
