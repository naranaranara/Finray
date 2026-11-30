"""Evaluate direct queries at every native endpoint from the origin."""

import argparse
from pathlib import Path
from time import perf_counter, sleep
import json
import os
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from train import file_hash, load, load_partition, read
from query import DirectQueries


def await_checkpoint(path):
    seal = path.with_suffix(".json")
    deadline = perf_counter() + 2400
    while perf_counter() < deadline:
        if seal.exists():
            try:
                return read(seal)
            except json.JSONDecodeError:
                pass
        sleep(2)
    raise TimeoutError(seal)


def save_query_trajectory(folder, query, model, norm, seal, cid):
    n = len(query.problem.X)
    assert len(query) == 650
    q = np.lib.format.open_memmap(folder / "positions.npy", mode="w+", dtype=np.float32, shape=(650,n,3))
    rotations = np.lib.format.open_memmap(folder / "rotations.npy", mode="w+", dtype=np.float64, shape=(650,3,3))
    begin = perf_counter()
    for index in range(len(query)):
        point = query.predict(model, norm, index)
        q[index] = point.q.cpu().numpy()
        rotations[index] = point.object_rotation.cpu().numpy()
    assert np.isfinite(q).all() and np.isfinite(rotations).all()
    q.flush()
    rotations.flush()
    record = dict(count=len(query), frame_step=1, sequential_feedback=0, numeric_rescues=0,
        case=cid, checkpoint_sha256=seal["checkpoint_sha256"], loop_seconds=perf_counter()-begin)
    pending = folder / "rollout.tmp"
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    pending.rename(folder / "rollout.json")
    return record


@torch.no_grad()
def run(tail=False):
    assert "GPU-" in os.environ["CUDA_VISIBLE_DEVICES"] and torch.cuda.device_count() == 1
    settings = read(OUT / "protocol.json")
    cases, audit = load_partition(settings, "validation", "cuda:0")
    queries = {cid: DirectQueries(t.problem, t.initial, t.conditions) for cid, t in cases.items()}
    updates = settings["checkpoint_updates"][-1:] if tail else settings["checkpoint_updates"]
    for update in updates:
        name = f"update_{update:06d}"
        checkpoint = OUT / f"{name}.pt"
        seal = await_checkpoint(checkpoint)
        assert file_hash(checkpoint) == seal["checkpoint_sha256"]
        model, norm, payload = load(checkpoint, "cuda:0")
        assert payload["step"] == update and payload["resolved_config"]["output_contract"] == "frame_zero_time_query_v1"
        model.eval().requires_grad_(False)
        selected = list(reversed(list(queries.items())))[:5] if tail else list(queries.items())
        for cid, query in selected:
            folder = OUT / "validation" / name / cid
            if (folder / "rollout.json").exists() or (tail and folder.exists()):
                continue
            target = folder.with_name(cid+".staging") if tail else folder
            target.mkdir(parents=True, exist_ok=not tail)
            record = save_query_trajectory(target, query, model, norm, seal, cid)
            if tail:
                try:
                    target.rename(folder)
                except FileExistsError:
                    print("Validation already started for",cid,flush=True)
                    continue
            print(name, cid, round(record["loop_seconds"],2), flush=True)
    if not tail:
        (OUT / "validation_replay.json").write_text(json.dumps(audit,indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.tail)
