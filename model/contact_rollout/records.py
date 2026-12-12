"""Build one-step TRAIN response records using measured starting states."""
import pickle
from types import SimpleNamespace
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
from pgr.physics.sofa_free_motion import StiffnessAssemblyPlan
from .dynamics import Case, Finger, DT, SIDES, witness
from .finger_step import DeformableStep, SphereStep, FreeMotionSystem
from .graph import setup_finger, inputs

def prepare(cid, out, data):
    dest = out/"records"/(cid+".pkl")
    if dest.exists():
        return cid
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        folder = data/cid
        ctrl = np.load(folder/"controls.npy")
        pose = np.load(folder/"sphere_pose_xyz_xyzw.npy")
        rot = Rotation.from_quat(pose[:,3:]).as_matrix()
        twist = np.load(folder/"sphere_twist_linear_angular.npy")
        fingers = [Finger(s,folder) for s in SIDES]
        pos = [np.load(folder/(s+"_position_m.npy"),mmap_mode="r") for s in SIDES]
        vel = [np.load(folder/(s+"_velocity_m_s.npy"),mmap_mode="r") for s in SIDES]
        geo = np.load(folder/"geometry.npz")
        with np.load(folder/"source_metadata/reference.npz") as ref:
            local = ref["sphere_collision_local_m"]
            for j,(s,f) in enumerate(zip(SIDES,fingers)):
                setup_finger(f,ref,s)
                f.material = geo[s+"_surface_indices"]
                f.plan = StiffnessAssemblyPlan(f.system.deformable.tetrahedra,len(f.rest))
        frames = {114,125,144,167,188,205,227,247,283,308,328,351}
        for j,f in enumerate(fingers):
            old = False
            anchor = -100
            count = 0
            for k in range(110,351,3):
                hit = witness(pos[j][k],f.faces,pose[k,:3],local@rot[k].T+pose[k,:3])
                close = hit is not None and hit.gap<=51e-6
                if close!=old and k-anchor>=8 and count<3:
                    frames.update(range(k-4,k+6))
                    anchor,count = k,count+1
                old=close
        records=[]
        for frame in sorted(frames):
            i=frame-1
            u=ctrl[i]
            x_old=[p[i] for p in pos]
            systems,free=[],[]
            for j,f in enumerate(fingers):
                d=f.system.deformable
                step=DeformableStep(d.X,d.tetrahedra,torch.tensor(x_old[j]),torch.tensor(vel[j][i]),
                                    d.fixed_mask,d.prescribed_u,d.density_kg_m3,d.young_pa,d.poisson,d.external_force_n)
                system=FreeMotionSystem(step,f.system.sphere,torch.tensor(u[15:18]),DT,assembly_plan=f.plan)
                xf=system.free_motion().position_m.numpy()
                fixed=d.fixed_mask[:,0].numpy()
                xf[fixed]=f.rest[fixed]+u[9+3*j:12+3*j]
                systems.append(system)
                free.append(xf)
            case=SimpleNamespace(c={"ctrl":u[None]},local=local,center=pose[i,:3].copy(),rotation=rot[i].copy(),
                                 twist=twist[i].copy(),protected=[False],pairs=np.full((1,2,2),-1,int),
                                 inverse=np.r_[np.full(3,1/u[19]),np.full(3,1/(.4*u[19]*u[18]**2))])
            record={}
            class Collected(Exception):
                pass
            def capture(c,index,rows,hits,fs,x,old,pts,travel):
                graphs=inputs(c,index,rows,hits,fs,x,old,pts,travel)
                record.update(frame=frame, rows=rows, inverse=c.inverse, center=c.center,rot=c.rotation,
                              twist=c.twist.copy(), sides=[],free=[q[f.material].astype("f") for q,f in zip(x,fs)])
                for (r,j,h),(roi,features,adj,motion) in zip(hits,graphs):
                    rhs=np.zeros((len(x[j]),3,3))
                    rhs[h.nodes]=-DT**2*h.w[:,None,None]*np.eye(3)
                    response=systems[j].solve_response(rhs.reshape(-1,3)).reshape(rhs.shape)
                    # Subtract metres in float64, then store micrometres.
                    goal=(pos[j][frame,roi]-x[j][roi])*1e6
                    record["sides"].append(dict(j=j,r=r,features=features,adj=adj,motion=motion,
                            response=response[fs[j].material].astype("f"),local=response[roi].astype("f"),
                            target_um=goal.astype("f")))
                raise Collected()
            try:
                Case.step(case,0,fingers,free,x_old,None,contact_model=capture)
            except Collected:
                if record["sides"] and min(abs(s["motion"][0]) for s in record["sides"])<5:
                    records.append(record)
        assert records
        with dest.with_suffix(".tmp").open("wb") as file:
            pickle.dump(records,file,protocol=4)
        dest.with_suffix(".tmp").replace(dest)
        print(cid,len(records),flush=True)
    return cid
