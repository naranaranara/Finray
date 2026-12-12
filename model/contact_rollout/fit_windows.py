"""Fit the contact readout on self-fed TRAIN release windows."""
import copy
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import base
from pgr.losses.pgr import prepared_pgr_loss
from .graph import ContactGraph, predictor, setup_finger
from .dynamics import Finger, Case, Side, SIDES

class Window:
    def __init__(self,w,fingers,out):
        self.cid,self.start,self.length,self.kind=(w[k] for k in ("cid","start","length","kind"))
        loc=base.DATA/"cases"/self.cid
        first=self.start-1
        selected=slice(first,first+self.length)
        u=np.load(loc/"controls.npy")
        cmd=u[:,9:15].reshape(-1,2,3)
        with np.load(Path(__file__).with_name("boundary_commands.npz")) as template:
            template_q=template["d29_m075_c01_q"]
            norm=(template_q**2).sum(axis=0)
            gain=(cmd*template_q).sum(axis=0)/np.where(norm>0,norm,1)
            np.testing.assert_allclose(template_q*gain,cmd,atol=1e-12)
            velocity=template["d29_m075_c01_v"]*gain
        self.controls=dict(ctrl=u[selected],cmd=cmd[selected],cmd_v=velocity[selected])
        pose=np.load(loc/"sphere_pose_xyz_xyzw.npy")
        rot=Rotation.from_quat(pose[:,3:]).as_matrix()
        self.center,self.rotation=pose[first,:3],rot[first]
        self.twist=np.load(loc/"sphere_twist_linear_angular.npy")[first]
        with np.load(loc/"source_metadata/reference.npz") as ref, np.load(loc/"geometry.npz") as geo:
            self.cloud=ref["sphere_collision_local_m"]
            self.local=geo["sphere_local_m"]
            self.material=[geo[s+"_surface_indices"] for s in SIDES]
        rad,mass=u[first,18:20]
        self.inverse=np.r_[np.full(3,1/mass),np.full(3,1/(.4*mass*rad**2))]
        frames=np.arange(self.start,self.start+self.length)
        self.sphere_target=self.local@rot[frames].transpose(0,2,1)+pose[frames,None,:3]
        self.q,self.v,self.roi,self.target=[],[],[],[]
        for j,s in enumerate(SIDES):
            q=np.load(loc/(s+"_position_m.npy"),mmap_mode="r")
            v=np.load(loc/(s+"_velocity_m_s.npy"),mmap_mode="r")
            self.q.append(q[first].copy())
            self.v.append(v[first].copy())
            skin=fingers[j].skin
            rois=[]
            targets=[]
            for fr in frames:
                dist=abs(np.linalg.norm(q[fr,skin]-pose[fr,:3],axis=1)-rad)
                idx=skin[np.argpartition(dist,48)[:49]]
                rois.append(idx)
                targets.append(q[fr,idx])
            self.roi.append(rois)
            self.target.append(targets)
        obj=torch.load(out/"targets"/(self.cid+".pt"),map_location="cpu",weights_only=False)
        self.weights=obj["weights"]
        self.supervision=obj["targets"][int(frames[-1])]
        cache=obj["cache"]
        self.protected=np.array([cache[fr-1]["projected"] and cache[fr]["projected"] for fr in frames])
        self.seed_rotation=np.zeros((self.length,3,3))
        self.controls["center"]=np.zeros((self.length,3))
        self.controls["force"]=np.zeros((self.length,2,3))
        for t in np.flatnonzero(self.protected):
            item=cache[frames[t]]
            self.seed_rotation[t]=item["rotation"]
            self.controls["center"][t],self.controls["force"][t]=item["center"],item["force"]
            for s in SIDES:
                self.controls[f"{s}_{t+1}_nodes"],self.controls[f"{s}_{t+1}_weights"]=item[s]
        assert not np.any(self.protected[:-1]&~self.protected[1:])

    def init(self):
        c=Case.__new__(Case)
        c.c,c.local,c.inverse,c.protected=self.controls,self.cloud,self.inverse,self.protected
        c.center,c.rotation,c.twist=self.center.copy(),self.rotation.copy(),self.twist.copy()
        c.seed_rot=self.seed_rotation
        c.force=np.zeros((self.length,2,3))
        c.pairs=np.full((self.length,2,2),-1,int)
        c.centers=np.empty((self.length,3))
        c.rotations=np.empty((self.length,3,3))
        c.last_change=np.zeros(self.length)
        return c


def smooth_l1(x):
    a=abs(x)
    return np.where(a<1,.5*x*x,a-.5).mean()


def group_scores(windows,nets,fingers,pool,design):
    # All lanes start at their own recorded state only once. No target is
    # supplied to the predictor or the FEM step after initialization.
    lanes=[(w,k,w.init()) for w in windows for k in range(len(nets))]
    cases=[c for w,k,c in lanes]
    sides=[Side(j,cases,design,f"cuda:{j % torch.cuda.device_count()}") for j in range(2)]
    for j,side in enumerate(sides):
        side.s.q=side.s.x.new_tensor(np.stack([w.q[j] for w,k,c in lanes]))
        side.s.v=side.s.x.new_tensor(np.stack([w.v[j] for w,k,c in lanes]))
        side.old=side.s.q.cpu().numpy()
    callbacks=list(map(predictor,nets))
    accum=np.zeros((len(lanes),3))
    length=windows[0].length
    assert all(w.length==length for w in windows)
    for t in range(length):
        free=list(pool.map(lambda s:s.free(t),sides))
        loads=[np.zeros_like(x) for x in free]
        for n,(w,k,c) in enumerate(lanes):
            c.step(t,fingers,[x[n] for x in free],[s.old[n] for s in sides],[x[n] for x in loads],
                   contact_model=callbacks[k])
        list(pool.map(lambda s,load:s.commit(t,load),sides,loads))
        for n,(w,k,c) in enumerate(lanes):
            sphere=w.local@c.rotations[t].T+c.centers[t]
            for j,s in enumerate(sides):
                accum[n,0]+=smooth_l1((s.old[n,w.roi[j][t]]-w.target[j][t])*1e6)/2/length
            accum[n,1]+=smooth_l1((sphere-w.sphere_target[t])*2e5)/length
            if t==length-1:
                point=np.concatenate([s.old[n,w.material[j]] for j,s in enumerate(sides)]+[sphere])
                pos,prg,closing=w.weights
                accum[n,2]=pos*float(prepared_pgr_loss(torch.from_numpy(point).float(),w.supervision,prg,closing)[0])
    assert np.isfinite(accum).all()
    return [dict(cid=w.cid,kind=w.kind,start=w.start,length=length,arm=k,local=l[0],sphere=l[1],pgr=l[2],
                 cap_steps=int((c.last_change>=1e-12).sum())) for (w,k,c),l in zip(lanes,accum)]


def variants(net,stage):
    names=["incumbent"]
    models=[copy.deepcopy(net)]
    directions=(("normal_gain",.35),("normal_motion",.30)) if stage==0 else (("tangent_gain",.35),("normal_bias",.20))
    for name,step in directions:
        for sign in (-1,1):
            model=copy.deepcopy(net)
            head=model.output
            if name=="normal_gain":
                head.weight[0]*=1+sign*step
                head.bias[0]*=1+sign*step
            elif name=="tangent_gain":
                head.weight[1:]*=1+sign*step
                head.bias[1:]*=1+sign*step
            elif name=="normal_motion":
                # motion = [gap, normal travel, tangent 1 travel, tangent 2 travel, mass]
                head.weight[0,-4]+=sign*step
            else:
                head.bias[0]+=sign*step
            names.append(f"{name}{sign*step:+.2f}")
            models.append(model)
    return names,models


@torch.no_grad()
def fit_windows(seed,out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    plan=json.loads(Path(__file__).with_name("windows.json").read_bytes())
    net=ContactGraph().eval()
    source=out/"local.pt"
    local=torch.load(source,map_location="cpu",weights_only=True)
    assert local["seed"]==seed
    net.load_state_dict(local["state_dict"])
    design=base.DATA/"cases"/base.SPLITS["train_ids"][0]
    fingers=[Finger(s,design) for s in SIDES]
    with np.load(design/"source_metadata/reference.npz") as ref:
        for s,f in zip(SIDES,fingers):
            setup_finger(f,ref,s)
    windows=[Window(w,fingers,out) for w in plan]
    logs=[]
    with ThreadPoolExecutor(2) as pool:
        for stage in range(2):
            names,models=variants(net,stage)
            rows=[]
            for length in sorted({w.length for w in windows}):
                subset=[w for w in windows if w.length==length]
                for offset in range(0,len(subset),3):
                    chunk=subset[offset:offset+3]
                    rows+=group_scores(chunk,models,fingers,pool,design)
                    print("round",stage+1,"steps",length,[w.cid for w in chunk],flush=True)
            scores=[]
            for k in range(len(models)):
                score=np.mean([np.mean([r["local"]+r["sphere"]+r["pgr"] for r in rows if r["arm"]==k and r["kind"]==kind]) for kind in ("short","long")])
                scores.append(float(score))
            pick=int(np.argmin(scores))
            net=models[pick]
            logs.append(dict(round=stage+1,variants=names,objective=scores,selected=names[pick],rows=rows))
            (out/"training.json").write_text(json.dumps(logs,indent=2))
            print(names,scores,"selected",names[pick],flush=True)
    torch.save(dict(state_dict=net.state_dict(),seed=seed,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    fit="multi-step TRAIN coordinate search",rounds=len(logs)),out/"contact.pt")
