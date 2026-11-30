"""Long continuation of the matched lift-offset pair (protocol.json). Reads the source run read-only."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / "finray_lift_decomposition"
sys.path.insert(0, str(SRC))
import run as base  # noqa: E402

START = 4200
TARGET = 42000
CHECKPOINTS = (8400, 14000, 28000, 42000)


def train(arm, seed):
    assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and torch.cuda.device_count() == 1
    dest = OUT / f"{arm}_s{seed}"
    dest.mkdir(exist_ok=False)
    model, norm, payload, seal = base.restore(base.run_folder(arm, seed), START, "cuda:0")
    config = dict(payload["resolved_config"], long_continuation_target=TARGET)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    optimizer.load_state_dict(payload["optimizer_state"])
    assert {int(s["step"]) for s in optimizer.state.values()} == {START}
    cases, audit = base.load_cases("train", "cuda:0")
    queries = base.make_queries(cases, arm, norm)
    plan = base.schedule(dict(base.SPLITS, seed=seed, updates=base.INITIAL))
    if seed == 11:
        assert plan == base.read(base.DIRECT / "training_plan.json")["rows"]
    base.write(dest / "setup.json", dict(arm=arm, seed=seed, source_checkpoint_sha256=seal["checkpoint_sha256"],
               source_run_code_sha256=base.file_hash(SRC / "run.py"), protocol_sha256=base.file_hash(OUT / "protocol.json"),
               gpu=os.environ["CUDA_VISIBLE_DEVICES"], input_audit=audit))
    begin = perf_counter()
    model.train()
    with (dest / "training.jsonl").open("x", encoding="utf8", buffering=1) as stream:
        for step in range(START + 1, TARGET + 1):
            row = plan[(step - 1) % base.INITIAL]
            cid, index = row["case"], row["query"]
            optimizer.zero_grad(set_to_none=True)
            point = queries[cid].predict(model, norm, index)
            loss, values = base.loss_for_endpoint(point, cases[cid], norm, index, config)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm} {seed} {step}")
            optimizer.step()
            stream.write(json.dumps(dict(update=step, **row, loss=float(loss.detach()),
                                         position=float(values["base_position_loss"]), grad=float(grad)),
                                    allow_nan=False) + "\n")
            if step % 1000 == 0:
                print(arm, seed, step, f"{perf_counter() - begin:.1f}s", flush=True)
            if step in CHECKPOINTS:
                assert {int(s["step"]) for s in optimizer.state.values()} == {step}
                base.freeze(dest, model, norm, config, optimizer, step, perf_counter() - begin)
                fit = base.train_hold(model, queries, norm)
                base.write(dest / f"train_fit_{step:06d}.json", fit)
                print(arm, seed, step, "TRAIN", fit["matches"], round(fit["hold_height_mae_mm"], 4), flush=True)
                model.train()


@torch.no_grad()
def replay(arm, seed):
    assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and torch.cuda.device_count() == 1
    dest = OUT / f"{arm}_s{seed}"
    model, norm, _, seal = base.restore(dest, TARGET, "cuda:0")
    model.eval().requires_grad_(False)
    cases, audit = base.load_cases("validation", "cuda:0")
    queries = base.make_queries(cases, arm, norm)
    folder = dest / "validation" / f"update_{TARGET:06d}"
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
    parser.add_argument("command", choices=("train", "replay", "all"))
    parser.add_argument("--arm", choices=("input", "output"), required=True)
    parser.add_argument("--seed", type=int, default=11)
    a = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if a.command in ("train", "all"):
            train(a.arm, a.seed)
        if a.command in ("replay", "all"):
            replay(a.arm, a.seed)
