"""Paired A vs B comparison on validation at 42,000 updates (protocol.json metrics).

Benchmark metrics come from each arm's frozen-benchmark summary.json. Extra contact metrics use the same
face/gap definitions (finray_contact_benchmark/contact.py): signed gap bias/RMS on FEM contact faces,
near-face gap MAE, max penetration depth, and near-contact node error (FEM surface nodes within 3 mm of
the sphere on side-frames where FEM is within 0.1 mm of contact).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
sys.path.insert(0, str(RUNS / "finray_contact_benchmark"))
sys.path.insert(0, str(RUNS / "finray_direct_pgr_pi_prior"))
from contact import Trajectories, protocol, query  # noqa: E402
from compare_arms import read, validation_row  # noqa: E402

NS = 7104


def folder(arm, seed):
    if arm == "A" and seed == 11:
        return RUNS / "finray_lift_decomposition_long" / "output_s11" / "validation" / "update_042000"
    return OUT / f"{arm}_s{seed}" / "validation" / "update_042000"


def extra_case(args):
    root, cid = args
    settings = protocol()
    active_gap = settings["geometry"]["geometry_contact_gap_m"]
    near_gap = settings["geometry"]["fem_near_contact_gap_m"]
    t = Trajectories(cid, Path(root) / cid)
    acc = dict(bias_sum=0., bias_sq=0., bias_area=0., near_abs=0., near_area=0., max_pen=0., node_near=0., node_near_n=0,
               node_all=0., node_all_n=0)
    for index in range(1, settings["steps"] + 1):
        fem = t.fem(index); pred = t.prediction(index)
        radius = float(t.controls[index - 1, 18])
        fem_gap, _ = query(fem[0][t.faces], fem[1], radius, near_gap)
        active = fem_gap <= active_gap; near = fem_gap <= near_gap
        gap, _ = query(pred[0][t.faces], pred[1], radius, active_gap, near)
        acc["max_pen"] = max(acc["max_pen"], float(-gap.min()))
        if active.any():
            err = gap[active] - fem_gap[active]; w = t.area[active]
            acc["bias_sum"] += float(w @ err); acc["bias_sq"] += float(w @ err ** 2); acc["bias_area"] += float(w.sum())
        acc["near_abs"] += float(t.area[near] @ np.abs(gap[near] - fem_gap[near])); acc["near_area"] += float(t.area[near].sum())
        d = np.linalg.norm(pred[0][:2 * NS] - fem[0][:2 * NS], axis=1)
        acc["node_all"] += float(d.sum()); acc["node_all_n"] += d.size
        node_gap = np.linalg.norm(fem[0][:2 * NS] - fem[1], axis=1) - radius
        for side in (0, 1):
            s = slice(side * NS, (side + 1) * NS)
            if node_gap[s].min() <= 1e-4:
                m = node_gap[s] < 3e-3
                acc["node_near"] += float(d[s][m].sum()); acc["node_near_n"] += int(m.sum())
    return acc


def extras(root):
    ids = protocol()["cases"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(extra_case, [(str(root), cid) for cid in ids]))
    tot = {k: (max(p[k] for p in parts) if k == "max_pen" else sum(p[k] for p in parts)) for k in parts[0]}
    mean = tot["bias_sum"] / tot["bias_area"]
    return dict(contact_face_bias_um=1e6 * mean, contact_face_rms_um=1e6 * (tot["bias_sq"] / tot["bias_area"]) ** .5,
                near_face_gap_mae_um=1e6 * tot["near_abs"] / tot["near_area"], max_penetration_um=1e6 * tot["max_pen"],
                near_contact_node_error_mm=1e3 * tot["node_near"] / tot["node_near_n"],
                all_node_error_mm=1e3 * tot["node_all"] / tot["node_all_n"])


def row(arm, seed):
    root = folder(arm, seed)
    s = read(root / "summary.json")
    base = validation_row(s)
    cases = s["cases"]
    recall = s["totals"]["sums"].get("patch_recall")
    out = dict(outcomes=base["outcome_matches"], hold_mae_mm=base["hold_mae_mm"], surface_mae_mm=base["surface_mae_mm"],
               center_mae_mm=base["center_mae_mm"], patch_iou_pct=base["patch_iou_pct"],
               finger_pen_frames=base["finger_pen_frames"], false_contact=base["false_contact"],
               timely_separations=base["timely_separations"])
    out.update(extras(root))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", nargs="+", default=["A", "B"])
    a = p.parse_args()
    rows = {arm: row(arm, a.seed) for arm in a.arms}
    path = OUT / f"compare_s{a.seed}_{'_'.join(a.arms)}.json"
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")
    keys = list(next(iter(rows.values())).keys())
    print("metric".ljust(30) + "".join(arm.rjust(12) for arm in rows))
    for k in keys:
        print(k.ljust(30) + "".join((f"{rows[arm][k]:.3f}" if isinstance(rows[arm][k], float) else str(rows[arm][k])).rjust(12) for arm in rows))


if __name__ == "__main__":
    main()
