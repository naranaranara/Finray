"""Replay the released contact GNN with the native sampled floor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from contact_rollout.dynamics import Case, Finger, Side, SIDES
from contact_rollout.graph import ContactGraph, predictor, setup_finger


def load_proposal(query, model, norm, controls, folder, steps):
    with np.load(Path(__file__).parent/"contact_rollout/boundary_commands.npz") as commands:
        cmd = commands[folder.name+"_q"]
        velocity = commands[folder.name+"_v"]
    np.testing.assert_allclose(cmd, controls[:,9:15].reshape(-1,2,3), atol=1e-12, rtol=0)
    n = len(controls)
    proposal = dict(ctrl=controls,cmd=cmd,cmd_v=velocity,force=np.zeros((n,2,3)),
                    center=np.zeros((n,3)),rot=np.zeros((n,3,3)),projected=np.zeros(steps,dtype=bool))
    query.capture_contact_patches = True
    with np.load(folder/"geometry.npz") as geo:
        mapped = []
        for j, side in enumerate(SIDES):
            first = int(torch.where(query.problem.body_id==j)[0][0])
            mapped.append(geo[side+"_surface_indices"][query.fingers[j]["obs"].cpu().numpy()-first])
    for i in range(steps):
        point = query.predict(model,norm,i)
        if query.projection_state != "projected":
            continue
        proposal["projected"][i] = True
        proposal["force"][i] = query.last_forces.cpu().numpy()
        proposal["center"][i] = (point.q[query.sphere].double().mean(0)-point.object_rotation@query.cloud_offset).cpu().numpy()
        proposal["rot"][i] = point.object_rotation.cpu().numpy()
        for side, material, patch in zip(SIDES, mapped, query.last_contact_patches):
            proposal[f"{side}_{i+1}_nodes"] = material[patch.nodes.cpu().numpy()]
            proposal[f"{side}_{i+1}_weights"] = patch.weights.cpu().numpy()
    return proposal


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(11,23,47), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--surface-dir", type=Path, required=True)
    parser.add_argument("--quadratic-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, help="Paired base and contact weights with manifest")
    parser.add_argument("--cases", nargs="+", help="Subset of the eight published validation IDs")
    parser.add_argument("--steps", type=int, default=650)
    args = parser.parse_args()
    os.environ["FINRAY_DATA"] = str(args.data.resolve())
    import base
    from decoder import make_queries
    from run import load_tables
    ids = args.cases or base.SPLITS["validation_ids"]
    if not set(ids)<=set(base.SPLITS["validation_ids"]) or len(set(ids))!=len(ids):
        parser.error("Expected distinct validation case IDs")
    if not 1<=args.steps<=650:
        parser.error("--steps must be in [1, 650]")
    ckpt = args.checkpoint_dir or ROOT/"checkpoints/contact_rollout"/f"seed_{args.seed}"
    manifest = json.loads((ckpt/"manifest.json").read_bytes())
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((ckpt/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Unexpected checkpoint digest: {name}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    model,norm,payload,_ = base.restore(ckpt,4200,device)
    model.eval()
    net = ContactGraph().eval()
    state = torch.load(ckpt/"contact.pt",map_location="cpu",weights_only=True)
    if state["seed"] != args.seed or payload["resolved_config"]["seed"] != args.seed:
        raise ValueError("Mismatched seed in checkpoint")
    net.load_state_dict(state["state_dict"])
    update = predictor(net)
    from pgr.data.sofa import read_manifest, load_case
    records = {r["condition_id"]:r for r in read_manifest(base.DATA)["cases"]}
    raw = {cid:load_case(base.DATA,records[cid],device) for cid in ids}
    tables = load_tables(device,args.surface_dir,args.quadratic_dir)
    queries = make_queries(raw,norm,tables,args.quadratic_dir)
    cases = []
    surfaces = []
    for cid in ids:
        folder = base.DATA/"cases"/cid
        query = queries[cid]
        query.set_sag_profile(payload["resolved_config"]["sag_profile"])
        proposal = load_proposal(query,model,norm,np.load(folder/"controls.npy"),folder,args.steps)
        cases.append(Case(folder,proposal))
        with np.load(folder/"geometry.npz") as geo:
            surfaces.append([geo[side+"_surface_indices"] for side in SIDES])
    args.output.mkdir(parents=True,exist_ok=False)
    design = base.DATA/"cases"/ids[0]
    fingers = [Finger(side,design) for side in SIDES]
    with np.load(design/"source_metadata/reference.npz") as ref:
        for side,finger in zip(SIDES,fingers):
            setup_finger(finger,ref,side)
    sides = [Side(j,cases,design,"cuda:1" if j==1 and torch.cuda.device_count()>1 else device) for j in range(2)]
    skins = [[np.lib.format.open_memmap(args.output/f"{c.cid}_{side}.npy",mode="w+",dtype=np.float32,
              shape=(args.steps,len(nodes),3)) for side,nodes in zip(SIDES,material)] for c,material in zip(cases,surfaces)]
    with ThreadPoolExecutor(2) as pool:
        for i in range(args.steps):
            free = list(pool.map(lambda s:s.free(i),sides))
            loads = [np.zeros_like(x) for x in free]
            for k,c in enumerate(cases):
                c.step(i,fingers,[x[k] for x in free],[s.old[k] for s in sides],[x[k] for x in loads],update)
            list(pool.map(lambda s,load:s.commit(i,load),sides,loads))
            for k,material in enumerate(surfaces):
                for j,s in enumerate(sides):
                    skins[k][j][i] = s.old[k,material[j]]
    for c,skin in zip(cases,skins):
        for array in skin:
            array.flush()
        np.savez(args.output/(c.cid+".npz"),force_N=c.force[:args.steps],center=c.centers[:args.steps],
                 rotation=c.rotations[:args.steps],protected=c.protected[:args.steps],pairs=c.pairs[:args.steps])
    (args.output/"completed.json").write_text(json.dumps(dict(seed=args.seed,cases=ids,steps=args.steps,
                                                checkpoints=manifest["sha256"]),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
