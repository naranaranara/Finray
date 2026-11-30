"""Matched fine-tuning with an optional same-finger vector loss."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parent
BASE = RUNS/"finray_sofa_pgr_baseline14"
DATA = ROOT/"data"/"finray_sofa_settled_floor_v2"
sys.path.insert(0,str(ROOT/"src"))
from pgr.data.contracts import Targets
from pgr.data.grip import ensure_reference
from pgr.data.sofa import file_hash, load_case, read_manifest, verify_files
from pgr.data.trajectory import Trajectory
from pgr.training.checkpoint import load, parameter_digest, save
from pgr.training.grip import restore_adam
from pgr.training.pushforward import transition_loss


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,indent=2,allow_nan=False)


def parent_checkpoint():
    best = read(BASE/"checkpoint_selection.json")["TRAIN14"]["best"]
    path = RUNS/best["checkpoint"]
    assert best["update"]==39000 and file_hash(path)==best["checkpoint_sha256"]
    return path


def finger_edges(trajectory):
    problem = trajectory.problem
    e = problem.mesh_edges
    body = problem.body_id
    fixed = trajectory.conditions[0].fixed_mask.all(1)
    eligible = (body[e[0]]==body[e[1]]) & (body[e[0]]<2) & (~fixed[e[0]] | ~fixed[e[1]])
    return e[:,eligible].T.sort(1).values.unique(dim=0).T.contiguous()


def student_trajectories(trajectory,device,proto):
    path = OUT/"frozen_targets.npz"
    audit = read(OUT/"target_audit.json")
    assert file_hash(path)==audit["target_sha256"]
    assert trajectory.problem.simulation_id==proto["case"]==audit["case"]
    result = {}
    with np.load(path) as z:
        assert z["frame"].tolist()==proto["student_frames"]
        for j,k in enumerate(z["frame"].tolist()):
            c = trajectory.conditions[k]
            position = torch.from_numpy(z["prior_q"][j]).to(device)
            previous = torch.from_numpy(z["prior_previous_q"][j]).to(device)
            orientation = torch.from_numpy(z["prior_rotation"][j]).to(device)
            state = replace(trajectory.initial,q=position,velocity=(position-previous)/c.dt,object_rotation=orientation)
            end = torch.from_numpy(z["target"][j]).to(device)
            assert not end.requires_grad and torch.isfinite(end).all()
            assert torch.equal(end[c.fixed_mask],(trajectory.problem.X+c.prescribed_u)[c.fixed_mask])
            end_state = replace(state,q=end,velocity=(end-position)/c.dt)
            mask = torch.ones(len(position),dtype=torch.bool,device=device)
            task = Trajectory(trajectory.problem,state,[c],[state,end_state],[Targets(end,mask)],[None],{}).validate()
            ensure_reference(task,0)
            result[k] = task
    return result


def schedule(cfg,proto):
    trace = read(BASE/"train"/"actual_sampling_trace.json")
    size = len(cfg["train_ids"])*650
    assert len({(r["simulation_id"],r["start"]) for r in trace[:size]})==size
    rng = np.random.default_rng(proto["seed"])
    normal = rng.permutation(size)[:proto["normal_fem_updates_per_arm"]]
    frames = proto["student_frames"]
    cycles = proto["physics_updates_per_arm"]//len(frames)
    student = np.concatenate([rng.permutation(frames) for _ in range(cycles)])
    steps = []
    for i,k in zip(normal,student):
        steps.extend([dict(kind="fem",**trace[int(i)]),dict(kind="physics",start=int(k),prefix=0,
                                                           simulation_id=proto["case"])])
    assert len(steps)==proto["train_updates_per_arm"] and len(normal)==len(student)==128
    return steps


def optimize(arm, model, norm, optimizer, cfg, proto, steps, cases, students, edges):
    limit = 39000+proto["train_updates_per_arm"]
    loss_options = {k:cfg[k] for k in ("lambda_position","lambda_prg","closing_weight")}
    edge_std = norm.values[1][:3]*2**.5
    i,j = edges
    began = perf_counter()
    with (OUT/f"{arm}_training.jsonl").open("x",encoding="utf-8",buffering=1) as log:
        for u,s in enumerate(steps,1):
            is_physics = s["kind"]=="physics"
            task = students[s["start"]] if is_physics else cases[s["simulation_id"]]
            k = 0 if is_physics else s["start"]
            prefix = s["prefix"]
            ensure_reference(task,k+prefix)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            base,_,pred = transition_loss(model,task,k,prefix,norm,**loss_options)
            common = base["pgr"]
            extra = common.new_zeros(())
            if is_physics:
                error = pred.q-task.targets[0].next_q
                extra = ((error[i]-error[j])/edge_std).square().mean()*cfg["lambda_position"]
            loss = common+proto["relative_weight"]*extra if arm=="B" and is_physics else common
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {arm} loss at {u}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"],error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps(dict(update=39000+u,kind=s["kind"],common_loss=float(common.detach()),
                edge_loss=float(extra.detach()),total_loss=float(loss.detach()),grad_norm=float(grad)),
                allow_nan=False)+"\n")
            if u%64==0:
                print(arm,u,float(loss.detach()),flush=True)
    assert {int(s["step"]) for s in optimizer.state.values()}=={limit}
    assert all(torch.isfinite(tensor).all() for tensor in model.state_dict().values())
    checkpoint = OUT/f"{arm}.pt"
    final_config = dict(cfg,updates=limit,pilot_arm=arm,continuation_start_step=39000,
                        relative_loss_weight=proto["relative_weight"] if arm=="B" else 0.)
    save(checkpoint,model,norm,final_config,optimizer,limit)
    return dict(seconds=perf_counter()-began,updates=limit-39000,adam_step=limit,
        checkpoint_sha256=file_hash(checkpoint),final_digest=parameter_digest(model))


def run():
    proto = read(OUT/"protocol.json")
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="GPU-1ca1ec11-f4fc-e8d5-f403-bffdd9cb79d5"
    assert torch.cuda.device_count()==1
    device = "cuda:0"
    parent = parent_checkpoint()
    parent_sha = file_hash(parent)
    model,norm,payload = load(parent,device)
    cfg = payload["resolved_config"]
    train_ids = cfg["train_ids"]
    manifest = read_manifest(DATA)
    assert len(train_ids)==14 and set(train_ids)<=set(manifest["split"]["train"])
    assert proto["case"] in train_ids and proto["diagnostic_validation"] in manifest["split"]["validation"]
    audit = verify_files(DATA,manifest,train_ids)
    steps = schedule(cfg,proto)
    used = set(s["simulation_id"] for s in steps)
    cases = {r["condition_id"]:load_case(DATA,r,device,cache_references_on_cpu=True)
             for r in manifest["cases"] if r["condition_id"] in used}
    trajectory = cases[proto["case"]]
    edges = finger_edges(trajectory)
    assert edges.shape[0]==2 and edges.shape[1]>0 and (edges[0]<edges[1]).all()
    students = student_trajectories(trajectory,device,proto)
    init = parameter_digest(model)
    seal = file_hash(OUT/"frozen_targets.npz")
    write(OUT/"sampling.json",steps)
    write(OUT/"train_audit.json",dict(parent_sha256=parent_sha,frozen_targets_sha256=seal,initial_digest=init,
        edge_count=edges.shape[1],normal_training_cases=sorted(used),input_integrity=audit))
    result = {}
    for arm in ("A","B"):
        model,norm,payload = load(parent,device)
        assert parameter_digest(model)==init and file_hash(OUT/"frozen_targets.npz")==seal
        optimizer = restore_adam(model,payload)
        assert len(optimizer.state)==233 and payload["step"]==39000
        result[arm] = optimize(arm,model,norm,optimizer,cfg,proto,steps,cases,students,edges)
    assert file_hash(parent)==parent_sha and file_hash(OUT/"frozen_targets.npz")==seal
    write(OUT/"training_result.json",result)


if __name__=="__main__":
    torch.set_num_threads(2)
    run()
