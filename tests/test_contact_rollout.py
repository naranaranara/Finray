"""Check the released readout and paired checkpoint identity against all three fits."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"model"))
from contact_rollout.graph import ContactGraph


class ContactReadoutTest(unittest.TestCase):
    @torch.no_grad()
    def test_three_seed_readouts(self):
        features = torch.linspace(-1,1,49*11).reshape(49,11)
        neighbors = torch.eye(49).roll(1,1)
        motion = torch.tensor([.5,.25,0.,-.125,1.5])
        expected = {
            11: [.588216424,.919088781,-.020108536],
            23: [.586266518,.856784880,-.096722834],
            47: [.551055849,.902245760,-.045614161],
        }
        for seed, target in expected.items():
            with self.subTest(seed=seed):
                folder = ROOT/"checkpoints/contact_rollout"/f"seed_{seed}"
                manifest = json.loads((folder/"manifest.json").read_bytes())
                self.assertEqual(manifest["seed"],seed)
                for name,digest in manifest["sha256"].items():
                    self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(),digest)
                state = torch.load(folder/"contact.pt",map_location="cpu",weights_only=True)
                self.assertEqual(state["seed"],seed)
                model = ContactGraph().eval()
                model.load_state_dict(state["state_dict"])
                torch.testing.assert_close(model(features,neighbors,motion),torch.tensor(target),
                                           atol=1e-6,rtol=1e-6)
