"""Score the recorded predictions, with separate surface and volume validity."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
ROOT = RUNS.parent
DATA = ROOT/"data"/"finray_sofa_settled_floor_v2"
sys.path.insert(0,str(ROOT/"src"))
from pgr.evaluation.sofa_quality import closest_points_on_triangles
from surface_checks import first_intersection, hierarchy

GAP_TOL = 1e-9
TRI_TOL = 1e-10
CONTACT = 50e-6
LIFT = 51e-6


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def det(q,tets):
    x = q[tets]
    return np.einsum("ij,ij->i",np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),x[:,3]-x[:,0])


class InteriorReconstruction:
    """NumPy/SciPy version of the legacy harmonic displacement audit."""
    def __init__(self,a,g):
        left = len(a["left_X_m"])
        self.x = np.concatenate((a["left_X_m"],a["right_X_m"]))
        self.tets = np.concatenate((a["left_tetrahedra"],left+a["right_tetrahedra"]))
        self.surface = np.r_[g["left_surface_indices"],left+g["right_surface_indices"]]
        self.fixed = np.r_[a["left_constrained_indices"],left+a["right_constrained_indices"]]
        known = np.union1d(self.surface,self.fixed)
        self.inner = np.setdiff1d(np.arange(len(self.x)),known)
        self.side = (self.fixed>=left).astype(int)
        v = self.x[self.tets]
        e = v[:,1:]-v[:,:1]
        jac = np.linalg.det(e)
        assert (jac>0).all()
        gradient = np.linalg.inv(e).transpose(0,2,1)
        gradient = np.concatenate((-gradient.sum(1,keepdims=True),gradient),axis=1)
        elemental = (jac/6)[:,None,None]*(gradient@gradient.transpose(0,2,1))
        t = self.tets
        S = sparse.coo_matrix((elemental.ravel(),(np.repeat(t,4,axis=1).ravel(),np.tile(t,(1,4)).ravel())),
                              shape=(len(self.x),len(self.x))).tocsr()
        self.inner_known = S[self.inner][:,known]
        self.known = known
        self.factor = splu(S[self.inner][:,self.inner].tocsc())

    def reconstruct(self,q,cmd):
        u = np.zeros_like(self.x)
        u[self.surface] = q-self.x[self.surface]
        u[self.fixed] = cmd[self.side]
        u[self.inner] = self.factor.solve(-(self.inner_known@u[self.known]))
        return self.x+u


def inside_surface(center,triangles):
    if (center<triangles.min(axis=(0,1))).any() or (center>triangles.max(axis=(0,1))).any():
        return False
    a,b,c = (triangles-center).transpose(1,0,2)
    x,y,z = (np.linalg.norm(v,axis=1) for v in (a,b,c))
    pair = lambda u,v: np.einsum("ij,ij->i",u,v)
    angle = np.arctan2(pair(a,np.cross(b,c)),x*y*z+pair(a,b)*z+pair(b,c)*x+pair(c,a)*y)
    return bool(abs(angle.sum()/(2*np.pi))>=.5)


def sphere_gap(center,triangles,radius):
    p = triangles-center
    lo,hi = p.min(1),p.max(1)
    lower = np.linalg.norm(np.maximum(np.maximum(lo,-hi),0.),axis=1)
    upper = np.sqrt(np.square(p).sum(2).min())
    ids = np.flatnonzero(lower<=upper+1e-12)
    values,points = closest_points_on_triangles(center,triangles[ids])
    j = values.argmin()
    return float(values[j]-radius),points[j],inside_surface(center,triangles)


def task(rows,ref,step):
    criteria = ref["criteria"]
    if not rows or rows[-1]["frame"]!=650:
        return dict(outcome="incomplete")
    centers = np.asarray([ref["origin_center"]]+[r["center_m"] for r in rows])
    frames = np.r_[0,[r["frame"] for r in rows]]
    relative = centers-np.asarray(ref["command_mean"])[frames]
    hold = frames>=round(100*criteria["hold_start_s"])
    speed = np.linalg.norm(np.diff(centers,axis=0),axis=1)/(.01*step)
    final = frames[1:]>=round(100*criteria["final_speed_window_start_s"])
    height = float((centers[hold,0]-centers[0,0]).min())
    drift = float(np.linalg.norm(relative[hold]-relative[hold][0],axis=1).max())
    tail_speed = float(speed[final].max())
    pass_ = (height>=criteria["min_lift_height_m"] and drift<=criteria["max_hold_translation_drift_m"]
             and tail_speed<=criteria["max_final_second_speed_m_s"])
    lift_frames = [r["frame"] for r in rows if 250<r["frame"]<=450 and r["floor_m"]>LIFT]
    return dict(outcome="success" if pass_ else "failure",hold_height_mm=1000*height,hold_drift_mm=1000*drift,
        final_speed_mm_s=1000*tail_speed,first_lift_frame=lift_frames[0] if lift_frames else None,
        above_at_lift_start=next(r["floor_m"]>LIFT for r in rows if r["frame"]==250))


def score(folder,cid,run,*,fem=False):
    data = DATA/"cases"/cid
    reference = read(RUNS/"finray_impulse_validation8"/cid/"fem_task_reference.json")
    ref_data = reference["rows"]
    step = run["frame_step"]
    if not fem:
        coords = np.load(folder/"positions.npy",mmap_mode="r")
        rotations = np.load(folder/"rotations.npy",mmap_mode="r")
        assert len(coords)==len(rotations)==650//step
    with np.load(data/"geometry.npz") as z,np.load(data/"source_metadata"/"reference.npz") as a:
        rec = InteriorReconstruction(a,z)
        obj = z["body_id"]==2
        faces = z["faces"][~obj[z["faces"]].any(1)]
        side = z["body_id"][faces[:,0]]
        assert len(rec.surface)==int((~obj).sum())
        ref_geo = z["X"].astype(np.float32).astype(np.float64)
        offset = ref_geo[obj].mean(0)-z["sphere_initial_center_m"]
        r0 = z["sphere_initial_rotation"]
        sens = [z[k+"_surface_indices"] for k in ("left","right")]
    controls = np.load(data/"controls.npy",mmap_mode="r")
    true_x = [np.load(data/f"{side}_position_m.npy",mmap_mode="r") for side in ("left","right")]
    sizes = [faces[side==i] for i in (0,1)]
    rest = det(rec.x,rec.tets)
    to_surface = np.full(len(rec.x),-1)
    to_surface[rec.surface] = np.arange(len(rec.surface))
    pure = (to_surface[rec.tets]>=0).all(1)
    tree = hierarchy(ref_geo,faces)
    rest_tri = ref_geo[faces]
    area0 = np.linalg.norm(np.cross(rest_tri[:,1]-rest_tri[:,0],rest_tri[:,2]-rest_tri[:,0]),axis=1)
    assert (area0>0).all()
    rows = []
    for k in range(1,650//step+1):
        f = k*step
        ctrl = controls[f-1]
        target = ref_data[f-1]
        truth = np.concatenate([x[f,ix] for x,ix in zip(true_x,sens)])
        q = ref_geo.copy() if fem else coords[k-1].astype(np.float64)
        if fem:
            q[~obj] = truth
            center = np.asarray(target["center_m"])
            pose = Rotation.from_quat(target["quat_xyzw"])
            v = np.concatenate([x[f] for x in true_x])
        else:
            r = rotations[k-1]
            center = q[obj].mean(0)-r@offset
            pose = Rotation.from_matrix(r@r0)
            v = rec.reconstruct(q[~obj],ctrl[9:15].reshape(2,3))
        e = q[~obj]-truth
        rot_err = np.rad2deg((pose*Rotation.from_quat(target["quat_xyzw"]).inv()).magnitude())
        j = det(v,rec.tets)/rest
        tri = q[faces]
        area_ratio = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/area0
        hit = first_intersection(q,faces,*tree,TRI_TOL)
        contacts = []
        for i,tri_ids in enumerate(sizes):
            gap,point,inside = sphere_gap(center,q[tri_ids],ctrl[18])
            cop = target["support_m"][i]
            contacts.append(dict(gap_m=gap,inside=inside,near=bool(gap<=CONTACT or inside),
                fem_support=cop is not None,
                location_error_mm=None if cop is None or (gap>CONTACT and not inside) else
                    float(1000*np.linalg.norm(point-np.asarray(cop)))))
        floor = float(center[0]-ctrl[22]-ctrl[18])
        flag = bool(floor<-GAP_TOL or any(c["gap_m"]<-GAP_TOL or c["inside"] for c in contacts))
        intersection = None if hit[0]<0 else [int(i) for i in hit]
        rows.append(dict(frame=f, center_m=center.tolist(), rotation_deg=float(rot_err),
            center_error_mm=float(1000*np.linalg.norm(center-target["center_m"])),
            surface_error_mm=float(1000*np.sqrt(np.square(e).sum(1).mean())),
            floor_m=floor,contacts=contacts,intersection=intersection,min_triangle_area_ratio=float(area_ratio.min()),
            surface_fault=bool(flag or intersection is not None or area_ratio.min()<=1e-8),
            min_J=float(j.min()),min_surface_only_J=float(j[pure].min())))
    return summarize(rows,reference,step)


def summarize(rows,reference,step):
    def first(predicate):
        return next((r["frame"] for r in rows if predicate(r)),None)
    contact = [c for row in rows for c in row["contacts"]]
    detected = [c["location_error_mm"] for c in contact if c["location_error_mm"] is not None]
    failed = first(lambda r:r["surface_fault"])
    s = task(rows,reference,step)
    s["fem_outcome"] = reference["source_outcome"]["outcome"]
    s["matches_fem"] = bool(s["outcome"]==s["fem_outcome"])
    s["surface_valid_to_end"] = failed is None
    means = {key:float(np.mean([r[key] for r in rows]))
             for key in ("center_error_mm","surface_error_mm","rotation_deg")}
    return dict(rows=rows,score=dict(count=len(rows),frame_step=step,task=s,means=means,
        first_surface_fault=failed,first_nonincident_intersection=first(lambda r:r["intersection"] is not None),
        first_collapsed_triangle=first(lambda r:r["min_triangle_area_ratio"]<=1e-8),
        first_floor_overlap=first(lambda r:r["floor_m"]<-GAP_TOL),
        first_finger_sphere_overlap=first(lambda r:any(c["gap_m"]<-GAP_TOL or c["inside"] for c in r["contacts"])),
        first_volume_inversion=first(lambda r:r["min_J"]<=0),
        first_surface_only_tet_inversion=first(lambda r:r["min_surface_only_J"]<=0),
        support_positive=sum(c["fem_support"] for c in contact),support_detected=len(detected),
        support_false_positive=sum(c["near"] and not c["fem_support"] for c in contact),
        support_location_2mm_hits=sum(d<=2. for d in detected),support_mean_location_error_mm=float(np.mean(detected)) if detected else None))


def run(group, arm, *, follow=False):
    source = OUT/group/arm
    all_scores = {}
    ids = read(DATA/"manifest.json")["split"]["validation"]
    for cid in sorted(ids):
        folder = source/cid
        artifact = folder/"score.json"
        runfile = folder/"rollout.json"
        if follow:
            deadline = perf_counter()+1800
            while not runfile.exists():
                if perf_counter()>=deadline:
                    raise TimeoutError(f"rollout unavailable: {runfile}")
                sleep(2)
            # The writer creates the metadata after persisting both arrays.
            while True:
                try:
                    read(runfile)
                    break
                except json.JSONDecodeError:
                    if perf_counter()>=deadline:
                        raise TimeoutError(f"incomplete rollout metadata: {runfile}")
                    sleep(.25)
        if artifact.exists():
            all_scores[folder.name] = read(artifact)["score"]
        elif runfile.exists():
            begin = perf_counter()
            result = score(folder,folder.name,read(runfile))
            write(artifact,result)
            all_scores[folder.name] = result["score"]
            print(group,arm,folder.name,round(perf_counter()-begin,2),result["score"]["task"],flush=True)
    write(source/"summary.json",all_scores)


def score_fem():
    manifest = read(DATA/"manifest.json")
    source = OUT/"fem_surface_reference"
    source.mkdir(exist_ok=True)
    for cid in manifest["split"]["validation"]:
        folder = source/cid
        folder.mkdir(exist_ok=True)
        artifact = folder/"score.json"
        if artifact.exists():
            continue
        begin = perf_counter()
        result = score(folder,cid,{"frame_step":1},fem=True)
        write(artifact,result)
        print("FEM",cid,round(perf_counter()-begin,2),result["score"]["first_surface_fault"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=("surface","cadence","fem"))
    p.add_argument("arm",nargs="?")
    p.add_argument("--follow",action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.group=="fem":
            score_fem()
        else:
            if args.arm is None:
                p.error("an arm is required")
            run(args.group,args.arm,follow=args.follow)
