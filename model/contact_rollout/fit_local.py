"""Fit the graph on single 10 ms transitions with implicit-solve finite differences."""
import json
import pickle
from dataclasses import fields, replace
import numpy as np
import torch
import base
import training
from pgr.losses.pgr import prepared_pgr_loss
from .graph import ContactGraph
from .solver import native_solver

class ContactSystem:
    """Pack invariant geometry once for all forward and derivative evaluations."""
    def __init__(self,record):
        jac,velocity,compliance,friction=zip(*record["rows"])
        self.scale=np.sqrt(record["inverse"])
        self.jac=np.ascontiguousarray(np.vstack(jac)*self.scale)
        self.velocity=np.stack(velocity)
        self.compliance=np.stack(compliance)
        self.friction=np.array(friction)
        self.indices=np.array([s["r"] for s in record["sides"]])
        self.frames=[jac[i][:,:3].T for i in self.indices]

    def outputs(self,delta):
        velocity=self.velocity.copy()
        velocity[self.indices]+=delta*1e-4
        motion,change=np.zeros(6),np.zeros(1)
        impulses=np.zeros_like(velocity)
        native_solver()(len(velocity),self.jac,velocity.ravel(),self.compliance,self.friction,motion,change,impulses)
        expected=self.jac.T@impulses.ravel()
        if not np.all(np.abs(motion-expected)<=1e-11+1e-9*np.abs(expected)):
            raise FloatingPointError("Contact impulse momentum mismatch")
        force=[frame@impulses[i]*1e8 for frame,i in zip(self.frames,self.indices)]
        return np.concatenate([motion*self.scale,*force])


class CoupledSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx,delta,record):
        ctx.values=delta.detach().cpu().double().numpy()
        ctx.record=record
        return delta.new_tensor(record["system"].outputs(ctx.values),dtype=torch.float64)

    @staticmethod
    def backward(ctx,grad):
        vals=ctx.values
        out=np.zeros_like(vals)
        # 0.02 µm >> solver tolerance expressed as displacement for a 1 g sphere.
        step=.02
        for i,k in np.ndindex(vals.shape):
            shift=np.zeros_like(vals)
            shift[i,k]=step
            solve_local=ctx.record["system"].outputs
            derivative=(solve_local(vals+shift)-solve_local(vals-shift))/(2*step)
            out[i,k]=derivative @ grad.detach().cpu().numpy()
        return grad.new_tensor(out,dtype=torch.float32),None


def tensor(x):
    return torch.as_tensor(x)


def host_supervision(case,norm,frame,conf):
    # Build the full, original geometric supervision on GPU once. The small
    # GNN and the native contact solver share host memory during optimization.
    supervision=training.prepare_endpoint(case,norm,frame-1,conf)
    pairs=supervision.pairs
    if pairs is not None:
        pairs=replace(pairs,**{f.name:getattr(pairs,f.name).cpu() for f in fields(pairs)})
    arrays={f.name:getattr(supervision,f.name).cpu() for f in fields(supervision) if f.name!="pairs"}
    return replace(supervision,pairs=pairs,**arrays)


def objectives(net,r,conf):
    delta=torch.stack([net(s["features"],s["adj"],s["motion"]) for s in r["sides"]])
    y=CoupledSolve.apply(delta,r)
    forces=y[6:].reshape(-1,3).float()
    twist=tensor(r["twist"])+y[:6]
    a,b,c=twist[3:]*.01
    z=a*0
    skew=torch.stack((z,-c,b,c,z,-a,-b,a,z)).reshape(3,3)
    rot=torch.matrix_exp(skew)@tensor(r["rot"])
    sphere=(r["sphere_local"]@rot.T+tensor(r["center"])+.01*twist[:3]).float()
    patches=list(r["free"])
    local=[]
    for s,f in zip(r["sides"],forces):
        patches[s["j"]]=patches[s["j"]]+(s["response"]@f)*1e-6
        resid=(s["local"]@f-s["target_um"])/.1
        local.append(torch.exp(-s["motion"][0].abs())*
                     torch.nn.functional.smooth_l1_loss(resid,torch.zeros_like(resid)))
    point=torch.cat([*patches,sphere])
    pgr=conf["lambda_position"]*prepared_pgr_loss(point,r["supervision"],conf["lambda_prg"],conf["closing_weight"])[0]
    return pgr,torch.stack(local).mean()


def fit_local(seed, checkpoint, dest):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=ContactGraph()

    _,norm,payload,_=base.restore(checkpoint.parent,4200,"cuda:0")
    state=payload["model_state"]
    for name, layer in (("input",net.input),("message",net.message),("head",net.hidden)):
        layer[0].load_state_dict({k:state[f"contact_energy.{name}.0.{k}"] for k in ("weight","bias")})
    initial={k:v.clone() for k,v in net.state_dict().items()}
    conf=payload["resolved_config"]
    assert conf["seed"] == seed
    training.verify_pgr_config(conf)
    cases,_=base.load_cases("train","cuda:0")
    records=[]
    for cid in base.SPLITS["train_ids"]:
        case=cases[cid]
        case.references.host=None
        with np.load(base.DATA/"cases"/cid/"geometry.npz") as geo:
            sphere_local=tensor(geo["sphere_local_m"])
        path=dest/"records"/(cid+".pkl")
        with path.open("rb") as f:
            data=pickle.load(f)
        for r in data:
            r["system"]=ContactSystem(r)
            r["supervision"]=host_supervision(case,norm,r["frame"],conf)
            r["sphere_local"]=sphere_local
            r["free"]=[tensor(x) for x in r["free"]]
            for s in r["sides"]:
                for key in ("features","adj","motion","response","local","target_um"):
                    s[key]=tensor(s[key])
        records.extend(data)
        print("PGR targets",cid,len(data),flush=True)
    del cases
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    def means():
        with torch.no_grad():
            return np.mean([[float(t) for t in objectives(net,r,conf)] for r in records],axis=0).tolist()
    initial_losses=means()
    trace=[]
    for epoch in range(5):
        grads=[]
        for idx in rng.permutation(len(records)):
            loss=sum(objectives(net,records[idx],conf))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grads.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)))
            opt.step()
        losses=means()
        trace.append(dict(epoch=epoch+1,pgr=losses[0],local=losses[1],nonzero_grad=int(np.count_nonzero(grads))))
        print(trace[-1],flush=True)
    changes={k:float((v-initial[k]).norm()) for k,v in net.state_dict().items()}
    assert changes["message.0.weight"]>0 and changes["output.weight"]>0
    assert torch.isfinite(torch.tensor(losses)).all()
    torch.save(dict(state_dict=net.state_dict(),seed=seed,updates=5*len(records)),dest/"local.pt")
    (dest/"local_training.json").write_text(json.dumps(dict(records=len(records),updates=5*len(records),
            initial_pgr_local=initial_losses,trace=trace,parameter_delta=changes),indent=2))
