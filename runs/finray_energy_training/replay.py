"""Replay the frozen 42,000-update checkpoint of one step-2 arm on validation (8 x 650 endpoints)."""

import argparse
import os
from pathlib import Path
import sys

import torch
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT.parent.parent / "src"), str(OUT.parent / "finray_lift_decomposition")]
import run as base  # noqa: E402

UPDATE = 42000


@torch.no_grad()
def replay(arm, seed):
    assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and torch.cuda.device_count() == 1
    dest = OUT / f"{arm}_s{seed}"
    model, norm, _, seal = base.restore(dest, UPDATE, "cuda:0")
    model.eval().requires_grad_(False)
    cases, audit = base.load_cases("validation", "cuda:0")
    queries = base.make_queries(cases, "output", norm)
    folder = dest / "validation" / f"update_{UPDATE:06d}"
    for cid, query in queries.items():
        case = folder / cid
        if (case / "rollout.json").exists():
            continue
        case.mkdir(parents=True, exist_ok=True)
        stats = base.save_query_trajectory(case, query, model, norm, seal, cid)
        print(arm, seed, cid, f"{stats['loop_seconds']:.1f}s", flush=True)
    base.write(folder / "verified_inputs.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("A", "B"), required=True)
    parser.add_argument("--seed", type=int, choices=(11, 23, 47), required=True)
    a = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        replay(a.arm, a.seed)
