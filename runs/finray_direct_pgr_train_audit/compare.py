"""Compare frozen TRAIN14 predictions and FEM using the existing grasp task."""

from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
DIRECT = RUNS/"finray_direct_pgr"
BIN = Path(sys.executable).parent/"Library"/"bin"
DLL = os.add_dll_directory(str(BIN)) if os.name=="nt" and BIN.is_dir() else None
sys.path.insert(0,str(RUNS/"finray_surface_cadence"))
from score import DATA, LIFT, read, task


def load_source(case):
    folder = DATA/case["directory"]
    meta = folder/"source_metadata"

    def sealed(name):
        path = meta/name
        assert sha256(path.read_bytes()).hexdigest()==case["source_files_verified"][name]
        return read(path)

    official = sealed("outcome.json")
    criteria = sealed("common_config.json")["classification_criteria"]
    x = np.load(folder/"sphere_pose_xyz_xyzw.npy")[:,:3]
    command = np.load(folder/"base_command_xyz_m.npy").mean(1)
    controls = np.load(folder/"controls.npy")
    times = np.load(folder/"time_s.npy")
    np.testing.assert_allclose(times, np.arange(651)*.01, atol=1e-10, rtol=0)
    assert case["outcome"]==official["outcome"] and official["force_numerical_gate_pass"]
    ref = dict(origin_center=x[0].tolist(), command_mean=command, criteria=criteria)
    truth = evaluate(x[1:],controls,ref)
    np.testing.assert_allclose(truth["hold_height_mm"],1000*official["min_hold_height_m"],atol=1e-10,rtol=0)
    np.testing.assert_allclose(truth["hold_drift_mm"],1000*official["max_hold_relative_drift_m"],atol=1e-10,rtol=0)
    assert truth["outcome"]==official["outcome"]
    return ref,controls,truth,x


def evaluate(centers,controls,ref):
    floor = centers[:,0]-controls[:,18]-controls[:,22]
    rows = [dict(frame=i,center_m=x.tolist(),floor_m=float(gap))
            for i,(x,gap) in enumerate(zip(centers,floor),1)]
    s = task(rows,ref,1)
    prior_lift = next((i for i,x in enumerate(floor[:250],1) if x>LIFT),None)
    if s["above_at_lift_start"]:
        kind = "above_at_lift_start"
    elif s["first_lift_frame"] is not None:
        kind = "crossed_during_lift"
    else:
        kind = "no_crossing_during_lift"
    return dict(**s,lift_status=kind,first_above_threshold_before_or_at_lift_start=prior_lift)


def group(rows, label):
    members = [r for r in rows if r["fem"]["outcome"]==label]
    h = [r["predicted"]["hold_height_mm"] for r in members]
    fem = [r["fem"]["hold_height_mm"] for r in members]
    sampled = [r["supervised_hold_samples"]["predicted_min_mm"] for r in members]
    return dict(cases=len(members),predicted_range_mm=[min(h),max(h)],predicted_mean_mm=mean(h),
                fem_range_mm=[min(fem),max(fem)],fem_mean_mm=mean(fem),
                predicted_range_on_supervised_hold_samples_mm=[min(sampled),max(sampled)])


def validation_comparison():
    selected = read(DIRECT/"comparison.json")["selected_update"]
    cases = read(DIRECT/"validation"/f"update_{selected:06d}"/"summary.json")["cases"]
    rows = [dict(fem=dict(outcome=c["task"]["fem_outcome"]),predicted=c["task"]) for c in cases]
    groups = {}
    for label in ("success","failure"):
        heights = [r["predicted"]["hold_height_mm"] for r in rows if r["fem"]["outcome"]==label]
        groups[label] = dict(cases=len(heights),predicted_range_mm=[min(heights),max(heights)],
                             predicted_mean_mm=mean(heights))
    return groups,height_auc(rows)


def height_auc(rows):
    good = [r["predicted"]["hold_height_mm"] for r in rows if r["fem"]["outcome"]=="success"]
    bad = [r["predicted"]["hold_height_mm"] for r in rows if r["fem"]["outcome"]=="failure"]
    return mean(float(a>b)+.5*float(a==b) for a in good for b in bad)


def run():
    roster = read(DIRECT/"protocol.json")["train_ids"]
    selection = read(DIRECT/"comparison.json")
    digest = selection["selected_checkpoint_sha256"]
    assert digest==sha256((DIRECT/selection["selected_checkpoint"]).read_bytes()).hexdigest()
    updates = [json.loads(line) for line in (DIRECT/"training.jsonl").read_text().splitlines()]
    assert len(updates)==selection["selected_update"]
    data = {c["condition_id"]:c for c in read(DATA/"manifest.json")["cases"]}
    verified = [read(OUT/f"verified_inputs_part{i}.json") for i in (0,1)]
    assert set(cid for chunk in verified for cid in chunk["verified_cases"])==set(roster)
    rows = []
    for cid in roster:
        folder = OUT/"cases"/cid
        meta = read(folder/"replay.json")
        assert meta["checkpoint_sha256"]==digest and meta["frames"]==650
        assert meta["optimizer_updates"]==meta["sequential_feedback"]==meta["physical_rescues"]==meta["max_bc_error_m"]==0
        ref, controls, truth, x = load_source(data[cid])
        predicted = np.load(folder/"centers_m.npy")
        assert len(predicted)==650
        r = evaluate(predicted,controls,ref)
        hold_index = round(ref["criteria"]["hold_start_s"]*100)-1
        queried = [s["query"] for s in updates if s["case"]==cid]
        assert len(set(queried))==len(queried)==100
        sampled = np.asarray([index for index in queried if index>=hold_index])
        fitted_hold = dict(frames=len(sampled),
            predicted_min_mm=float(1000*(predicted[sampled,0]-x[0,0]).min()),
            fem_min_mm=float(1000*(x[sampled+1,0]-x[0,0]).min()))
        rows.append(dict(condition_id=cid,fem=truth,predicted=r,
                         supervised_hold_samples=fitted_hold,
                         sphere_center_mae_mm=float(1000*np.linalg.norm(predicted-x[1:],axis=1).mean())))

    val_groups, val_auc = validation_comparison()
    report = dict(checkpoint=selection["selected_checkpoint"],checkpoint_sha256=digest,
        train_group={label:group(rows,label) for label in ("success","failure")},
        validation_group=val_groups,
        train_hold_height_auc=height_auc(rows),validation_hold_height_auc=val_auc,
        train_hold_height_mae_mm=mean(abs(r["predicted"]["hold_height_mm"]-r["fem"]["hold_height_mm"]) for r in rows),
        train_outcome_counts={f"fem_{f}_predicted_{p}":sum(r["fem"]["outcome"]==f and r["predicted"]["outcome"]==p
                                                        for r in rows)
                              for f in ("success","failure") for p in ("success","failure")},
        matched_lift_status=sum(r["fem"]["lift_status"]==r["predicted"]["lift_status"] for r in rows),
        source_input_files_verified=sum(x["verified_files"] for x in verified), cases=rows)
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in report.items() if k!="cases"},indent=2))
    for r in rows:
        f,p=r["fem"],r["predicted"]
        print(r["condition_id"], f["outcome"], round(f["hold_height_mm"],3), round(p["hold_height_mm"],3),
              f["lift_status"],p["lift_status"], f["first_lift_frame"],p["first_lift_frame"])


if __name__=="__main__":
    run()
