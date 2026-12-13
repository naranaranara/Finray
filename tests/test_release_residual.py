import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pgr.models.decoder import FullQueries
from pgr.models.sphere_decoder import SphereSurface, supported_load
from pgr.metrics import full_force_metrics
from pgr.data.sphere_priors import closing_targets


class ReleaseResidualTest(unittest.TestCase):
    def test_closing_lookup_interpolates_only_supported_queries(self):
        strokes = np.array([.001, .002])
        direction = np.array([1., -.6])
        bank = dict(time_s=np.arange(1,251)*.01, radius=np.full(2,.015), z0=np.zeros(2),
                    mass=np.full(2,.001), command=np.tile(strokes[:,None,None]*direction,(1,250,1)),
                    dz=np.tile(strokes[:,None],(1,250)))
        commands = np.array([[.0015,-.0009],[.003,-.0018],[.0015,0.],[.0015,-.0009]], dtype="f4")
        z = closing_targets(bank, .015, 0., .0015, commands, [1.5,1.5,1.5,3.19])
        np.testing.assert_allclose(z[0], [.0015,1.])
        np.testing.assert_array_equal(z[1:], 0.)
        unseen = closing_targets(bank, .0155, 0., .0015, commands[:1], [1.5])
        np.testing.assert_array_equal(unseen, [[0., 0.]])

    def test_zero_load_keeps_patch_and_training_derivative(self):
        sag = torch.tensor([[1., 0., 0.], [1.0005, 0., 0.]], dtype=torch.double)
        surface = SphereSurface(dict(x_sag=sag, obs_local=torch.arange(2), G=torch.eye(6, dtype=sag.dtype)))
        center = sag.new_zeros(3)
        reference = surface.patch(center, 1.)
        with torch.no_grad():
            patch = surface.patch(center, 1.)
        for key in ("nodes", "weights", "geo", "stiffness_z"):
            self.assertTrue(torch.equal(getattr(patch, key), getattr(reference, key)))
        self.assertEqual(len(patch.nodes), 2)
        curvature = Mock(side_effect=torch.square)
        query = SimpleNamespace(curvatures=[curvature], row_layout=False)
        load = sag.new_zeros((1, 3), requires_grad=True)
        args = (query, [surface], [patch], [patch], load, [center])
        with torch.no_grad():
            self.assertTrue(torch.equal(FullQueries.finger_shapes(*args)[0][0], sag))
        curvature.assert_not_called()
        shape = FullQueries.finger_shapes(*args)[0][0]
        grad, = torch.autograd.grad(shape.sum(), load)
        torch.testing.assert_close(grad, torch.ones_like(load))

    def test_only_an_exactly_zero_vector_suppresses_all_three_components(self):
        geo = torch.tensor([[0., -0., 0.], [0., 1e-15, 0.], [.001, 0., -.001]], dtype=torch.double)
        residual = torch.tensor([[1., 2., 3.]] * 3, dtype=torch.double)
        actual = supported_load(geo, residual)
        self.assertTrue(torch.equal(actual[0], torch.zeros_like(actual[0])))
        self.assertTrue(torch.equal(actual[1:], (geo + residual)[1:]))

    def test_full_trajectory_force_denominators(self):
        # Two off observations, one weak contact, one strong contact, world forces in N.
        true = np.array([[0.,0.,0.],[0.,0.,1e-6],[1e-4,0.,0.],[0.,2e-3,0.]])
        pred = np.array([[0.,0.,0.],[0.,0.,2e-6],[0.,1e-4,0.],[0.,0.,0.]])
        result = full_force_metrics(pred, true)
        self.assertEqual((result["off_n"], result["false_n"], result["weak_hits"], result["strong_misses"]),
                         (2, 1, 1, 1))
        self.assertAlmostEqual(result["off_mean_force_mN"], .001)
        self.assertAlmostEqual(result["mean_vector_error_mN"], (.001 + np.sqrt(.02) + 2) / 4)
