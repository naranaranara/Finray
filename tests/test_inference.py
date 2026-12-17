"""Contracts for release assets and current and archived prediction metadata."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from finray.data.protocol import prediction_record
from finray.checkpoint import restore


class PredictionContractTest(unittest.TestCase):
    def test_packaged_sphere_checkpoint_loads_without_old_package(self):
        model, _, payload, _ = restore(ROOT / "checkpoints/sphere/seed_11", 42000, "cpu")
        self.assertEqual(payload["resolved_config"]["seed"], 11)
        self.assertEqual(len(model.processors), payload["resolved_config"]["rounds"])
        self.assertEqual(len(model.decoders), 3)

    def test_reads_old_and_new_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertEqual(prediction_record(folder).name, "prediction.json")
            (folder / "rollout.json").touch()
            self.assertEqual(prediction_record(folder).name, "rollout.json")
            (folder / "prediction.json").touch()
            self.assertEqual(prediction_record(folder).name, "prediction.json")

    def test_weights_and_prior_match_release(self):
        release = json.loads((ROOT / "configs/sphere/release.json").read_bytes())
        for seed in release["seeds"]:
            weight = ROOT / "checkpoints/sphere" / f"seed_{seed}" / f"update_{release['updates']:06d}.pt"
            digest = hashlib.sha256(weight.read_bytes()).hexdigest()
            self.assertEqual(digest, release["checkpoint_sha256"][str(seed)])
            self.assertEqual(digest, json.loads(weight.with_suffix(".json").read_bytes())["checkpoint_sha256"])
        self.assertEqual(hashlib.sha256((ROOT / release["settling_table"]).read_bytes()).hexdigest(),
                         release["settling_sha256"])
