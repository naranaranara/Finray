"""Apply the frozen contact benchmark to direct-query validation checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
from time import perf_counter, sleep

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent / "finray_contact_benchmark"
BIN = Path(sys.executable).parent / "Library" / "bin"
DLL = os.add_dll_directory(str(BIN)) if os.name=="nt" and BIN.is_dir() else None
sys.path.insert(0, str(BENCH))

from contact import Trajectories, contact_rows, endpoints, protocol, score, sums
from combine import combine, read
from threadpoolctl import threadpool_limits


def valid_record(folder):
    path = folder / "rollout.json"
    deadline = perf_counter()+3000
    while not path.exists():
        if perf_counter()>=deadline:
            raise TimeoutError(path)
        sleep(2)
    return read(path)


def evaluate_checkpoint_case(update, cid, root=OUT):
    folder = root / "validation" / f"update_{update:06d}" / cid
    output = folder / "contact_result.json"
    if output.exists():
        return update, cid, read(output)
    settings = protocol()
    meta = valid_record(folder)
    assert meta["count"]==650 and meta["sequential_feedback"]==meta["numeric_rescues"]==0
    with threadpool_limits(limits=1):
        strict = score(folder, cid, meta)
        rows = list(contact_rows(Trajectories(cid, folder), settings))
    s = strict["score"]
    previous_rows = strict["rows"]
    assert len(rows)==len(previous_rows)==settings["steps"]
    geometry = settings["geometry"]
    for row, expected in zip(rows, previous_rows):
        assert row["frame"]==expected["frame"]
        assert all(flag == (c["gap_m"] <= geometry["geometry_contact_gap_m"])
                   for flag,c in zip(row["pred_touch"], expected["contacts"]))
    inversion = s["first_volume_inversion"]
    cut = len(rows) if inversion is None else inversion-1
    shape = {k:s[k] for k in ("first_surface_fault", "first_nonincident_intersection", "first_collapsed_triangle",
                              "first_volume_inversion","first_surface_only_tet_inversion",
                              "first_floor_overlap","first_finger_sphere_overlap")}
    shape["strict_first_fault"] = min((value for value in (inversion, shape["first_surface_fault"])
                                       if value is not None), default=None)
    fingers = [max(0., -min(x["gap_m"] for x in r["contacts"])) for r in previous_rows]
    floor = [max(0., -r["floor_m"]) for r in previous_rows]
    depth = geometry["penetration_diagnostic_m"]
    result = dict(
        cid=cid,sums=sums(rows),before_first_inversion=sums(rows[:cut]),at_or_after_first_inversion=sums(rows[cut:]),
        fem_events=endpoints(rows,"fem_touch"),predicted_events=endpoints(rows,"pred_touch"),
        shape=shape,rigid=s["means"],task=s["task"],support={
            k:s[k] for k in ("support_positive","support_detected","support_false_positive",
                             "support_location_2mm_hits","support_mean_location_error_mm")},
        geometry_side_confusion={
            f"{a}{b}":sum(f==bool(a) and p==bool(b) for r in rows for f,p in zip(r["fem_touch"],r["pred_touch"]))
            for a in (0,1) for b in (0,1)},
        finger_max_penetration_mm=1000*max(fingers),floor_max_penetration_mm=1000*max(floor),
        finger_frames_over_point1_mm=sum(x>depth for x in fingers),
        floor_frames_over_point1_mm=sum(x>depth for x in floor),
    )
    for name, data in (("strict.json",strict),("contact_rows.json",rows),("contact_result.json",result)):
        (folder/name).write_text(json.dumps(data,allow_nan=False,indent=2)+"\n",encoding="utf8")
    return update,cid,result


def selection_metrics(totals, cases, limit):
    pairs = [(f["separation"],p["separation"]) for case in cases
             for f,p in zip(case["fem_events"],case["predicted_events"])]
    true = sum(f is not None for f,_ in pairs)
    predicted = sum(p is not None for _,p in pairs)
    timely = sum(f is not None and p is not None and abs(p-f)<=limit for f,p in pairs)
    f1 = 2*timely/(true+predicted) if true+predicted else 0.
    iou = totals["sums"]["patch_iou"] or 0.
    harmonic = 2*iou*f1/(iou+f1) if iou+f1 else 0.
    return dict(harmonic=harmonic, patch_iou=iou, timely_separation_f1=f1,
                timely_separations=timely, fem_separations=true,predicted_separations=predicted,
                gap_mae_mm=totals["sums"]["normal_gap_mae_mm"])


def score_all(workers):
    setup = read(OUT/"protocol.json")
    settings = protocol()
    assert setup["validation_ids"]==settings["cases"]
    ids = settings["cases"]
    table = {update:{} for update in setup["checkpoint_updates"]}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate_checkpoint_case, update, cid) for update in table for cid in ids]
        for future in as_completed(futures):
            update,cid,result = future.result()
            table[update][cid] = result
            print("scored",update,cid,flush=True)
            if len(table[update])==len(ids):
                cases = [table[update][cid] for cid in ids]
                totals = combine(cases,settings)
                metrics = selection_metrics(totals,cases,setup["separation_tolerance_frames"])
                report = dict(selection=metrics,totals=totals,cases=cases)
                folder = OUT/"validation"/f"update_{update:06d}"
                (folder/"summary.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    score_all(parser.parse_args().workers)
