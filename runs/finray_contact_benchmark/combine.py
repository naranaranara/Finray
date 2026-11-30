"""Aggregate the frozen contact metrics over the common evaluation cohort."""

import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def ratio(n, d):
    return n / d if d else None


def group(s):
    out = dict(
        frames=s["frames"],
        fem_near_area_times_frames_m2=s["near_area"],
        normal_gap_mae_mm=ratio(1000 * s["gap_abs"], s["near_area"]),
        patch_iou=ratio(s["patch_intersection"], s["patch_union"]),
        geom_patch_recall=ratio(s["patch_intersection"], s["fem_area"]),
        geom_patch_precision=ratio(s["patch_intersection"], s["pred_area"]),
        relative_normal_mae_mm_s=ratio(1000 * s["normal_abs"], s["near_area"]),
        relative_tangent_mae_mm_s=ratio(1000 * s["tangent_abs"], s["near_area"]),
        active_relative_normal_mae_mm_s=ratio(1000 * s["contact_normal_abs"], s["fem_area"]),
        active_relative_tangent_mae_mm_s=ratio(1000 * s["contact_tangent_abs"], s["fem_area"]),
        floor_gap_mae_mm=ratio(1000 * s["floor_gap_abs"], s["frames"]),
    )
    return out


def aggregate_groups(cases, key):
    return group({name: sum(case[key][name] for case in cases)
                  for name in cases[0][key]})


def aggregate_events(cases, key, dt):
    events = [(fem[key], pred[key]) for c in cases
              for fem, pred in zip(c["fem_events"], c["predicted_events"])]
    matched = [dt * (p - f) for f, p in events if f is not None and p is not None]
    return dict(
        fem_events=sum(f is not None for f, _ in events),
        predicted_events=sum(p is not None for _, p in events),
        paired=len(matched),
        missed=sum(f is not None and p is None for f, p in events),
        extra=sum(f is None and p is not None for f, p in events),
        paired_mae_s=mean(abs(x) for x in matched) if matched else None,
        paired_signed_mean_s=mean(matched) if matched else None,
    )


def evaluate_case(arm, cid, settings):
    c = read(OUT / "scores" / arm / cid / "contact.json")
    strict = read(RUNS / c["strict_audit"])
    rows = strict["rows"]
    s = strict["score"]
    task = s["task"]
    cutoff = settings["geometry"]["penetration_diagnostic_m"]
    finger_depths = [max(0., -min(contact["gap_m"] for contact in r["contacts"])) for r in rows]
    floor_depths = [max(0., -r["floor_m"]) for r in rows]
    assert len(rows) == settings["steps"] and rows[-1]["frame"] == settings["steps"]
    shape = {
        k: s[k] for k in ("first_surface_fault", "first_nonincident_intersection",
                          "first_collapsed_triangle", "first_volume_inversion",
                          "first_surface_only_tet_inversion", "first_floor_overlap",
                          "first_finger_sphere_overlap")
    }
    shape["strict_first_fault"] = min((v for v in (shape["first_surface_fault"],
                                                     shape["first_volume_inversion"])
                                       if v is not None), default=None)
    return dict(
        cid=cid, sums=c["sums"], before_first_inversion=c["before_first_inversion"],
        at_or_after_first_inversion=c["at_or_after_first_inversion"],
        fem_events=c["fem_events"], predicted_events=c["predicted_events"], shape=shape,
        rigid=s["means"], task=task,
        support={k: s[k] for k in ("support_positive", "support_detected",
                                   "support_false_positive", "support_location_2mm_hits",
                                   "support_mean_location_error_mm")},
        geometry_side_confusion={
            f"{fem}{pred}": sum(f == bool(fem) and p == bool(pred) for r in c["rows"]
                                 for f, p in zip(r["fem_touch"], r["pred_touch"]))
            for fem in (0, 1) for pred in (0, 1)
        },
        finger_max_penetration_mm=1000 * max(finger_depths),
        floor_max_penetration_mm=1000 * max(floor_depths),
        finger_frames_over_point1_mm=sum(d > cutoff for d in finger_depths),
        floor_frames_over_point1_mm=sum(d > cutoff for d in floor_depths),
    )


def combine(cases, settings):
    totals = {key: aggregate_groups(cases, key)
              for key in ("sums", "before_first_inversion", "at_or_after_first_inversion")}
    totals["events"] = {key: aggregate_events(cases, key, settings["native_step_s"])
                        for key in ("onset", "separation")}
    totals["rigid"] = {key: mean(c["rigid"][key] for c in cases)
                       for key in cases[0]["rigid"]}
    totals["support"] = {
        key: sum(c["support"][key] for c in cases)
        for key in ("support_positive", "support_detected", "support_false_positive",
                    "support_location_2mm_hits")
    }
    totals["support"]["location_mae_mm"] = ratio(
        sum(c["support"]["support_mean_location_error_mm"] * c["support"]["support_detected"]
            for c in cases if c["support"]["support_detected"]),
        totals["support"]["support_detected"],
    )
    totals["task"] = {
        f"fem_{fem}_pred_{pred}": sum(c["task"]["fem_outcome"] == fem
                                    and c["task"]["outcome"] == pred for c in cases)
        for fem in ("success", "failure") for pred in ("success", "failure")
    }
    totals["strict_valid_cases"] = sum(c["shape"]["strict_first_fault"] is None for c in cases)
    totals["surface_crossing_cases"] = sum(c["shape"]["first_nonincident_intersection"] is not None for c in cases)
    totals["inverted_volume_cases"] = sum(c["shape"]["first_volume_inversion"] is not None for c in cases)
    totals["geometry_side_confusion"] = {
        k: sum(c["geometry_side_confusion"][k] for c in cases)
        for k in cases[0]["geometry_side_confusion"]
    }
    for mode in ("finger", "floor"):
        count = mode + "_frames_over_point1_mm"
        peak = mode + "_max_penetration_mm"
        totals[count] = sum(c[count] for c in cases)
        totals[peak] = max(c[peak] for c in cases)
    return totals


if __name__ == "__main__":
    settings = read(OUT / "protocol.json")
    report = {}
    for arm in ("train14", "A", "B"):
        records = [evaluate_case(arm, cid, settings) for cid in settings["cases"]]
        report[arm] = dict(totals=combine(records, settings), cases=records)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({arm: r["totals"] for arm, r in report.items()}, indent=2, allow_nan=False))
