"""Score the floor-lower-bound copies of A and B seed 11 and tabulate them (frozen benchmark + extras)."""

import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "finray_label_curve"))
sys.path.insert(0, str(OUT))
import compare  # noqa: E402  (also puts compare_arms on the path)
from compare_arms import read, validation_row  # noqa: E402
from score_curve import score_validation  # noqa: E402


def main():
    rows = {}
    for arm in ("A_s11", "B_s11"):
        root = OUT / "floor_structure_check" / arm
        v = root / "validation" / "update_042000"
        if not (v / "summary.json").exists():
            score_validation(root, 42000, 4)
        s = read(v / "summary.json"); b = validation_row(s); su = s["totals"]["sums"]
        r = dict(outcomes=b["outcome_matches"], hold_mae_mm=b["hold_mae_mm"], surface_mae_mm=b["surface_mae_mm"],
                 center_mae_mm=b["center_mae_mm"], patch_iou_pct=b["patch_iou_pct"], recall_pct=100 * su["geom_patch_recall"],
                 finger_pen_frames=b["finger_pen_frames"], floor_pen_frames=b["floor_pen_frames"], false_contact=b["false_contact"])
        r.update(compare.extras(v))
        rows[arm + "+floor"] = r
    (OUT / "floor_structure_check" / "compare_s11.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")
    keys = list(next(iter(rows.values())))
    print("metric".ljust(30) + "".join(k.rjust(14) for k in rows))
    for k in keys:
        print(k.ljust(30) + "".join((f"{rows[a][k]:.3f}" if isinstance(rows[a][k], float) else str(rows[a][k])).rjust(14) for a in rows))


if __name__ == "__main__":
    main()
