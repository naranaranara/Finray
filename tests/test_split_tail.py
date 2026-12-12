"""Check matching initialization and gradient routing on a small contact graph."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pgr.models.factory import architecture
from pgr.models.grip import GripGNN, mesh_geometry, spatial_pool_geometry


class SplitTailTest(unittest.TestCase):
    def test_split(self):
        torch.manual_seed(11)
        model = GripGNN(architecture(width=8))
        model.model_config = {}
        x = torch.randn(9, 6)
        edges = torch.tensor([[0, 1, 3, 4, 6, 7], [1, 2, 4, 5, 7, 8]])
        world = torch.tensor([[1, 4, 7, 8], [6, 7, 1, 4]])
        nodes = torch.randn(9, 9)
        nodes[:, :3] = torch.eye(3).repeat_interleave(3, dim=0)
        ref = dict(node=nodes, mesh_ij=torch.randn(6, 5), mesh_ji=torch.randn(6, 5),
                   fixed_mesh_inputs=mesh_geometry(x, edges))
        ids = torch.arange(6, 9)
        mask = nodes[:, 2] == 1
        ref["fixed_object_pool"] = (ids, *spatial_pool_geometry(x, world, ref, mask, x.dtype))
        inputs = (x, edges, torch.randn(1, 23), world, ref)
        before = model(*inputs)
        model.split_force_tail()
        force, pose = model(*inputs)
        torch.testing.assert_close((force, pose), before, atol=0, rtol=0)
        shared = model.processors[3].gammaNN_New.lin_last.weight
        pose_tail = model.processors[4].gammaNN_New.lin_last.weight
        force_tail = model.force_processors[0].gammaNN_New.lin_last.weight
        self.assertNotEqual(pose_tail.data_ptr(), force_tail.data_ptr())
        for output, own, other in ((force, force_tail, pose_tail), (pose, pose_tail, force_tail)):
            grads = torch.autograd.grad(output.square().sum(), (shared, own, other),
                                        retain_graph=True, allow_unused=True)
            self.assertGreater(grads[0].norm().item(), 0)
            self.assertGreater(grads[1].norm().item(), 0)
            self.assertIsNone(grads[2])
        with self.assertRaises(ValueError):
            model.split_force_tail()
