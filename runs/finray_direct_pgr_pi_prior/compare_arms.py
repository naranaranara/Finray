"""Tabulate control vs P (update 0 and 1,400) vs I on validation and TRAIN14."""

import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


VALIDATION = {
    "control": RUNS / "finray_direct_pgr/validation/update_001400/summary.json",
    "P@0": OUT / "P/validation/update_000000/summary.json",
    "P@1400": OUT / "P/validation/update_001400/summary.json",
    "I@1400": OUT / "I/validation/update_001400/summary.json",
    "F@0": OUT / "F/validation/update_000000/summary.json",
    "F@1400": OUT / "F/validation/update_001400/summary.json",
}
TRAIN = {
    "control": RUNS / "finray_direct_pgr_train_audit/summary.json",
    "P@0": OUT / "P/train_replay/update_000000/summary.json",
    "P@1400": OUT / "P/train_replay/update_001400/summary.json",
    "I@1400": OUT / "I/train_replay/update_001400/summary.json",
    "F@0": OUT / "F/train_replay/update_000000/summary.json",
    "F@1400": OUT / "F/train_replay/update_001400/summary.json",
}


def validation_row(s):
    t = s["totals"]; cases = s["cases"]
    data = RUNS.parent / "data" / "finray_sofa_settled_floor_v2" / "cases"
    fem = {c["cid"]: 1000 * read(data / c["cid"] / "source_metadata" / "outcome.json")["min_hold_height_m"] for c in cases}
    sep = t["events"]["separation"]
    return dict(
        outcome_matches=sum(c["task"]["matches_fem"] for c in cases),
        hold_mae_mm=mean(abs(c["task"]["hold_height_mm"] - fem[c["cid"]]) for c in cases),
        success_reproduced=t["task"]["fem_success_pred_success"],
        timely_separations=s["selection"]["timely_separations"],
        separation_paired=sep["paired"], separation_mae_s=sep["paired_mae_s"],
        patch_iou_pct=100 * t["sums"]["patch_iou"], gap_mae_mm=t["sums"]["normal_gap_mae_mm"],
        center_mae_mm=t["rigid"]["center_error_mm"], surface_mae_mm=t["rigid"]["surface_error_mm"],
        rotation_deg=t["rigid"]["rotation_deg"], support_2mm_hits=t["support"]["support_location_2mm_hits"],
        false_contact=t["geometry_side_confusion"]["01"], finger_pen_frames=t["finger_frames_over_point1_mm"],
        floor_pen_frames=t["floor_frames_over_point1_mm"], inverted_cases=t["inverted_volume_cases"],
        surface_crossing_cases=t["surface_crossing_cases"])


def train_row(s):
    counts = s["train_outcome_counts"]
    centers = s.get("sphere_center_mae_mm") or mean(c["sphere_center_mae_mm"] for c in s["cases"])
    return dict(outcome_matches=counts["fem_success_predicted_success"] + counts["fem_failure_predicted_failure"],
                hold_mae_mm=s["train_hold_height_mae_mm"], hold_auc=s["train_hold_height_auc"],
                lift_status_matches=s["matched_lift_status"], center_mae_mm=centers)


def main():
    report = dict(validation={k: validation_row(read(p)) for k, p in VALIDATION.items() if p.exists()},
                  train={k: train_row(read(p)) for k, p in TRAIN.items() if p.exists()})
    # validation hold-height MAE needs FEM hold heights from the TRAIN-style task; take them from case rows
    for name, path in VALIDATION.items():
        if not path.exists():
            continue
        cases = read(path)["cases"]
        report["validation"][name]["predicted_hold_mm"] = {c["cid"]: round(c["task"]["hold_height_mm"], 3) for c in cases}
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    for split, rows in report.items():
        print("==", split)
        keys = [k for k in next(iter(rows.values())) if k != "predicted_hold_mm"]
        print("metric".ljust(24) + "".join(n.rjust(11) for n in rows))
        for k in keys:
            print(k.ljust(24) + "".join((f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k])).rjust(11) for r in rows.values()))


if __name__ == "__main__":
    main()
