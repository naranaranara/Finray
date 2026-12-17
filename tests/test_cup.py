"""Synthetic cup mechanics and ordered replay checks. No trajectory files required."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pgr.contact.cup import Patch, candidates, merge_rows, object_forces, solve_normal
from pgr.inference.replay import _predict_cup


def patch(z, force):
    return Patch(np.array([0., 0., force]), np.empty(0, int), np.empty((0, 3)),
                 np.empty(0), np.array([0., 0., z]), np.zeros(3))


class CupTest(unittest.TestCase):
    def test_candidates_use_inside_of_face_and_keep_order(self):
        tri = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        face = np.array([[0, 1, 2]])
        samples = np.array([[.1, .2, .001], [.1, .2, -.001], [.8, .8, .001]])
        rows = candidates(tri, face, samples, cKDTree(samples), .002)
        np.testing.assert_array_equal(rows[1], [0])
        np.testing.assert_allclose(rows[2], [[.7, .1, .2]])
        self.assertIs(merge_rows(rows, rows, len(samples)), rows)
        empty = candidates(tri + 10, face, samples, cKDTree(samples), .002)
        self.assertEqual(len(empty[0]), 0)

    def test_face_can_span_the_query_box_with_all_vertices_outside(self):
        triangle = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
        points = np.array([[0., 0., .001]])
        rows = candidates(triangle, np.array([[0, 1, 2]]), points, cKDTree(points), .002)
        np.testing.assert_allclose(rows[2], [[.25, .25, .5]])

    def test_complementarity_couples_neighbors(self):
        W = np.array([[2., 1.], [1., 2.]])
        for gap, expected in [([-3., -3.], [1., 1.]), ([-2., -.3], [1., 0.]), ([1., 2.], [0., 0.])]:
            load = solve_normal(W, np.array(gap))
            np.testing.assert_allclose(load, expected)
            self.assertTrue(np.all(W @ load + gap >= -1e-6))

    def test_both_projections_and_no_unilateral_residual(self):
        weight = np.array([-.01, 0., 0.])
        residual = np.tile([-.003, .006, .005], (2, 1))
        pair = [patch(-.6, -.02), patch(.6, .02)]
        on = object_forces(pair, residual, weight, True)
        np.testing.assert_allclose(on.sum(0), -weight, atol=1e-12)
        np.testing.assert_allclose(np.cross([p.arm for p in pair], on).sum(0), 0, atol=1e-12)
        partial = object_forces(pair, residual, weight, False)
        np.testing.assert_allclose(partial.sum(0), [.006, 0., 0.], atol=1e-12)
        np.testing.assert_allclose(partial[:, 2], [.02, -.02])
        self.assertAlmostEqual(object_forces(pair, residual*3, weight, False)[:, 0].sum(), .01)
        single = object_forces([pair[0], patch(.6, 0.)], residual, weight, True)
        np.testing.assert_array_equal(single[1], 0)
        np.testing.assert_allclose(single[0], [.003, -.006, .02])

    def test_ordered_cpu_stage_including_last_frame(self):
        class Query:
            def predict(self, model, norm, index):
                self.last_residual = torch.full((2, 3), float(index))
                self.projection_state = "projected" if index else "off"
                return SimpleNamespace(q=torch.full((1, 3), float(index)), object_rotation=torch.eye(3))

        seen = []

        def refine(t, x, rotation, residual, gate):
            seen.append((t, gate))
            return x + t, residual

        positions, forces = np.empty((3, 1, 3)), np.empty((3, 2, 3))
        _predict_cup(Query(), None, None, SimpleNamespace(predict=refine),
                     positions, np.empty((3, 3, 3)), forces)
        self.assertEqual(seen, [(1, False), (2, True), (3, True)])
        np.testing.assert_array_equal(positions[:, 0, 0], [1, 3, 5])
        np.testing.assert_array_equal(forces[:, 0, 0], [0, 1, 2])
