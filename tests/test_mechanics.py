"""Check the cached quadratic form against QR differentiation on a strained tet."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pgr.mechanics.quadratic_response import QuadraticResponse


class QuadraticResponseTest(unittest.TestCase):
    def test_element_force_and_gradient(self):
        rest = np.vstack((np.zeros(3), np.eye(3)))
        sag = rest.copy()
        sag[2] += [.04, -.03, .02]
        empty = np.empty((2, 0), dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tet.npz"
            np.savez(path, surface_sha256="test", tets=[[0, 1, 2, 3]], sag=sag,
                     interior=[3], observed=[0, 1, 2], grad=[np.vstack((-np.ones(3), np.eye(3)))],
                     local=[rest], volume=[1/6], inverse=np.eye(3), mu=1., lam=2.,
                     Ksi_ij=empty, Kis_ij=empty, Ksi_values=[], Kis_values=[])
            response = QuadraticResponse(path, "test", torch.eye(9, dtype=torch.float64))
        generator = torch.Generator().manual_seed(11)
        u = torch.randn(4, 3, dtype=torch.float64, generator=generator, requires_grad=True)
        probe = torch.randn(4, 3, dtype=torch.float64, generator=generator)
        direct = response.force_curvature(u)
        direct_grad, = torch.autograd.grad((direct * probe).sum(), u)
        response.coefficients = response.element_coefficients()
        cached = response.force_curvature(u)
        cached_grad, = torch.autograd.grad((cached * probe).sum(), u)
        torch.testing.assert_close(cached, direct, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(cached_grad, direct_grad, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(response.force_curvature(u[:1].expand_as(u)), torch.zeros_like(u))
