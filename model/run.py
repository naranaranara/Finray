"""Train the final Fin Ray model or replay a checkpoint on validation."""

import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import base
from decoder import make_queries
import training


def load_tables(device, surface_dir, quadratic_dir):
    manifest = base.read(base.OUT / "tables_manifest.json")
    tables = []
    for side, entry in manifest.items():
        surface = surface_dir / f"force_decoder_tables_{side}.npz"
        curvature = quadratic_dir / f"{side}.npz"
        for path, digest in ((surface, entry["sha256"]), (curvature, entry["quadratic_sha256"])):
            if base.file_hash(path) != digest:
                raise ValueError(f"Unexpected mechanics table: {path}")
        with np.load(surface) as data:
            tables.append(dict(G=torch.as_tensor(data["G"], device=device),
                               x_sag=torch.as_tensor(data["x_sag_surface"], device=device, dtype=torch.float32),
                               obs_local=torch.as_tensor(data["obs_local"], device=device)))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "replay"))
    parser.add_argument("--seed", required=True, type=int, choices=(11, 23, 47))
    parser.add_argument("--surface-dir", required=True, type=Path)
    parser.add_argument("--quadratic-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, help="Defaults to the released weights for this seed")
    parser.add_argument("--init-dir", type=Path, help="Matched step-zero checkpoint and setup for training")
    args = parser.parse_args()
    tables = partial(load_tables, surface_dir=args.surface_dir, quadratic_dir=args.quadratic_dir)
    queries = partial(make_queries, quadratic_dir=args.quadratic_dir)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if args.command == "train":
            if not args.init_dir:
                parser.error("training requires --init-dir")
            training.train(args.seed, args.output, args.init_dir, queries, tables)
        else:
            if args.output.exists():
                parser.error("--output must be a new directory for each replay")
            folder = args.checkpoint_dir or ROOT / "checkpoints" / f"seed_{args.seed}"
            training.replay(folder, args.output, queries, tables)


if __name__ == "__main__":
    main()
