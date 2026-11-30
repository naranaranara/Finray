"""Score one curve run with the frozen validation contact benchmark and the TRAIN14 grasp task."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
DIRECT = RUNS / "finray_direct_pgr"
sys.path.insert(0, str(DIRECT))
sys.path.insert(0, str(RUNS / "finray_direct_pgr_train_audit"))
from score_direct import combine, evaluate_checkpoint_case, protocol, read, selection_metrics  # noqa: E402
import compare  # noqa: E402


def score_validation(root, update, workers):
    setup = read(DIRECT / "protocol.json")
    settings = protocol()
    ids = settings["cases"]; assert setup["validation_ids"] == ids
    table = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate_checkpoint_case, update, cid, root) for cid in ids]
        for future in as_completed(futures):
            _, cid, result = future.result(); table[cid] = result
            print("scored", root.name, cid, flush=True)
    cases = [table[cid] for cid in ids]
    totals = combine(cases, settings)
    report = dict(selection=selection_metrics(totals, cases, setup["separation_tolerance_frames"]), totals=totals, cases=cases)
    (root / "validation" / f"update_{update:06d}" / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8")


def score_train(root, update):
    roster = read(DIRECT / "protocol.json")["train_ids"]
    data = {c["condition_id"]: c for c in read(compare.DATA / "manifest.json")["cases"]}
    rows = []
    for cid in roster:
        folder = root / "train_replay" / f"update_{update:06d}" / cid
        meta = read(folder / "replay.json")
        assert meta["frames"] == 650 and meta["max_bc_error_m"] == 0
        ref, controls, truth, x = compare.load_source(data[cid])
        predicted = np.load(folder / "centers_m.npy")
        r = compare.evaluate(predicted, controls, ref)
        rows.append(dict(condition_id=cid, in_budget=meta["in_budget"], fem=truth, predicted=r,
                         sphere_center_mae_mm=float(1000 * np.linalg.norm(predicted - x[1:], axis=1).mean())))

    def block(subset):
        if not subset:
            return None
        return dict(n=len(subset),
                    outcome_matches=sum(r["fem"]["outcome"] == r["predicted"]["outcome"] for r in subset),
                    hold_height_mae_mm=mean(abs(r["predicted"]["hold_height_mm"] - r["fem"]["hold_height_mm"]) for r in subset),
                    sphere_center_mae_mm=mean(r["sphere_center_mae_mm"] for r in subset))
    report = dict(all=block(rows), in_budget=block([r for r in rows if r["in_budget"]]),
                  unseen=block([r for r in rows if not r["in_budget"]]), cases=rows)
    (root / "train_replay" / f"update_{update:06d}" / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--update", type=int, default=1400)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    root = OUT / a.run
    score_validation(root, a.update, a.workers)
    score_train(root, a.update)
    print("done", a.run, flush=True)
