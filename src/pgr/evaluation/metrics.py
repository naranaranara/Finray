"""Score sealed Fin Ray predictions against the matching SOFA trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
from pathlib import Path
import numpy as np
from pgr.data.protocol import SPHERE_CONFIG, DATA, grasp_criteria, load_protocol
from pgr.inference import prediction_record
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

NS = 7104
LIFT = 51e-6
SIDES = ("left", "right")
HOLD = range(451, 651)

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

CASES = read(SPHERE_CONFIG / "protocol.json")["validation_ids"]


class Trajectories:
    def __init__(self, cid, folder, device="cpu"):
        import torch
        from pgr.geometry.object_surface import build_surface, mesh_spec
        meta = read(prediction_record(folder))
        data = DATA / "cases" / cid
        self.controls = np.load(data / "controls.npy", mmap_mode="r")
        spec = meta.get("object_surface")
        if spec is None:
            spec = read(data / "case.json").get("object_surface", {"kind": "sphere_mesh"})
        torch.set_num_threads(1)
        self.device = device
        self.mesh = build_surface(mesh_spec(spec, self.controls[0, 18]), device, data)
        self.predicted = np.load(folder / "positions.npy", mmap_mode="r")
        self.relative_rotations = np.load(folder / "rotations.npy", mmap_mode="r")
        assert len(self.predicted) == len(self.relative_rotations) == 650
        self.original = [np.load(data / f"{side}_position_m.npy", mmap_mode="r")
                         for side in ("left", "right")]
        self.poses = np.load(data / "sphere_pose_xyz_xyzw.npy", mmap_mode="r")
        self.rotations = Rotation.from_quat(self.poses[:, 3:]).as_matrix()
        with np.load(data / "geometry.npz") as g:
            self.surface = [g[f"{side}_surface_indices"] for side in ("left", "right")]
            self.sphere = g["body_id"] == 2
            assert not self.sphere[:sum(map(len, self.surface))].any()
            self.rest = g["X"].astype(np.float32).astype(np.float64)
            self.offset = self.rest[self.sphere].mean(0) - g["sphere_initial_center_m"]
            self.initial_rotation = g["sphere_initial_rotation"]
            self.faces = g["faces"][~self.sphere[g["faces"]].any(1)]
            self.side = g["body_id"][self.faces[:, 0]]
            self.fixed = g["fixed_mask"]
            self.body = g["body_id"]
        rest_triangles = self.rest[self.faces]
        a, b, c = rest_triangles.transpose(1, 0, 2)
        self.area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        assert (self.area > 0).all()
        nodes, axes = np.nonzero(self.fixed)
        q_fixed = (self.rest[nodes, axes].astype(np.float32) +
                   self.controls[:, 9:15].astype(np.float32)[:, self.body[nodes] * 3 + axes])
        assert np.array_equal(self.predicted[:, nodes, axes], q_fixed)
        assert np.isfinite(self.predicted).all() and np.isfinite(self.relative_rotations).all()

    def face_gaps(self, frame, cutoff, required=None):
        import torch
        x,center,rotation = frame
        tensor = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=self.device)
        keep = None if required is None else tensor(required)
        return self.mesh.triangle_gaps(tensor(x[self.faces]),tensor(rotation),tensor(center),cutoff,keep).cpu().numpy()

    def node_gaps(self, frame):
        import torch
        x,center,rotation = frame
        nodes = x[~self.sphere]
        tensor = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=self.device)
        return self.mesh.distance(tensor(nodes),tensor(rotation),tensor(center),cutoff=.003).cpu().numpy()

    def floor_gap(self, frame, floor):
        _,center,rotation = frame
        return center[0]+float((self.mesh.V.numpy() @ rotation[0]).min())-floor

    def fem(self, frame):
        x = self.rest.copy()
        x[~self.sphere] = np.concatenate([a[frame, ids] for a, ids in zip(self.original, self.surface)])
        return x, self.poses[frame, :3], self.rotations[frame]

    def prediction(self, frame):
        q = self.predicted[frame - 1].astype(np.float64)
        relative = self.relative_rotations[frame - 1]
        center = q[self.sphere].mean(0) - relative @ self.offset
        return q, center, relative @ self.initial_rotation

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

def sofa_contacts(cid, frames):
    import h5py
    record = read(DATA / "cases" / cid / "case.json")
    dt = record["dt_s"]
    native_dt = record.get("native_dt_s", dt)
    stride = round(dt / native_dt)
    if stride < 1 or not np.isclose(stride * native_dt, dt, atol=1e-12, rtol=0):
        raise ValueError(f"Contact times do not align with prepared frames for {cid}")
    with h5py.File(DATA / "source_contacts" / f"{cid}.h5", "r") as h:
        for f in frames:
            native = f * stride
            g = h["frames"][f"{native:06d}"]
            assert g.attrs["solver_step_index"] == native
            yield f, [g["forces"][f"{side}_sphere"] for side in SIDES]


def sofa_hold(cid, frames=HOLD):
    return {f: np.array([side["force_on_sphere_world_N"][:].sum(0) for side in pair])
            for f, pair in sofa_contacts(cid, frames)}


def full_force_metrics(predicted, truth):
    """Input arrays contain world-frame loads on the object, in newtons."""
    err = np.linalg.norm(predicted - truth, axis=-1) * 1000
    mag = np.linalg.norm(predicted, axis=-1) * 1000
    actual = np.linalg.norm(truth, axis=-1) * 1000
    off = actual <= .001
    weak = ~off & (actual <= .1)
    strong = actual > 1.
    active = mag > .001
    return dict(finger_frames=int(err.size), mean_vector_error_mN=float(err.mean()),
                loaded_vector_error_mN=float(err[~off].mean()) if (~off).any() else None,
                off_n=int(off.sum()), off_mean_force_mN=float(mag[off].mean()) if off.any() else None,
                false_n=int((off & active).sum()), weak_n=int(weak.sum()), weak_hits=int((weak & active).sum()),
                strong_n=int(strong.sum()), strong_misses=int((strong & ~active).sum()))


def range_stats(pred, true):
    p, t = np.asarray(pred) * 1e3, np.asarray(true) * 1e3
    c = np.linalg.norm(t, axis=1) > 1e-3
    pz, tz = np.abs(p[c, 2]), np.abs(t[c, 2])
    varying = len(tz)>1 and np.ptp(tz)>0
    closing = tz > 0
    return dict(points=int(c.sum()),
                true_closing_range_mN=[float(tz.min()),float(tz.max())] if len(tz) else None,
                pred_closing_range_mN=[float(pz.min()),float(pz.max())] if len(pz) else None,
                closing_slope=float(np.polyfit(tz,pz,1)[0]) if varying else None,
                closing_corr=float(np.corrcoef(tz,pz)[0,1]) if varying and np.ptp(pz)>0 else None,
                mean_abs_closing_mN=float(np.abs(pz-tz).mean()) if len(tz) else None,
                mean_rel_closing_pct=float(100*(np.abs(pz[closing]-tz[closing])/tz[closing]).mean()) if closing.any() else None,
                mean_abs_vertical_mN=float(np.abs(p[c,0]-t[c,0]).mean()) if c.any() else None,
                false_force_mN=float(np.linalg.norm(p[~c],axis=1).mean()) if (~c).any() else None)


def extra_case(args):
    root, cid, device = args if len(args) == 3 else (*args, "cpu")
    active_gap, near_gap = 50e-6, 1e-3
    t = Trajectories(cid, Path(root) / cid, device)
    acc = dict(bias_sum=0., bias_sq=0., bias_area=0., near_abs=0., near_area=0., max_pen=0., node_near=0., node_near_n=0,
               node_all=0., node_all_n=0)
    for index in range(1, 651):
        fem = t.fem(index); pred = t.prediction(index)
        fem_gap = t.face_gaps(fem, near_gap)
        active = fem_gap <= active_gap; near = fem_gap <= near_gap
        gap = t.face_gaps(pred, active_gap, near)
        acc["max_pen"] = max(acc["max_pen"], float(-gap.min()))
        if active.any():
            err = gap[active] - fem_gap[active]; w = t.area[active]
            acc["bias_sum"] += float(w @ err); acc["bias_sq"] += float(w @ err ** 2); acc["bias_area"] += float(w.sum())
        acc["near_abs"] += float(t.area[near] @ np.abs(gap[near] - fem_gap[near])); acc["near_area"] += float(t.area[near].sum())
        d = np.linalg.norm(pred[0][:2 * NS] - fem[0][:2 * NS], axis=1)
        acc["node_all"] += float(d.sum()); acc["node_all_n"] += d.size
        node_gap = t.node_gaps(fem)
        for side in (0, 1):
            s = slice(side * NS, (side + 1) * NS)
            if node_gap[s].min() <= 1e-4:
                m = node_gap[s] < 3e-3
                acc["node_near"] += float(d[s][m].sum()); acc["node_near_n"] += int(m.sum())
    return acc


def extras(root, ids, device="cpu"):
    """Face-gap and node metrics. On a GPU device the cases run in sequence."""
    jobs = [(str(root), cid, device) for cid in ids]
    if device == "cpu":
        with ProcessPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(extra_case, jobs))
    else:
        parts = [extra_case(job) for job in jobs]
    tot = {k: (max(p[k] for p in parts) if k == "max_pen" else sum(p[k] for p in parts)) for k in parts[0]}
    mean = tot["bias_sum"] / tot["bias_area"] if tot["bias_area"] else None
    return dict(contact_face_bias_um=1e6 * mean if mean is not None else None, contact_face_rms_um=1e6 * (tot["bias_sq"] / tot["bias_area"]) ** .5 if tot["bias_area"] else None,
                near_face_gap_mae_um=1e6 * tot["near_abs"] / tot["near_area"] if tot["near_area"] else None, max_penetration_um=1e6 * tot["max_pen"],
                near_contact_node_error_mm=1e3 * tot["node_near"] / tot["node_near_n"] if tot["node_near_n"] else None,
                all_node_error_mm=1e3 * tot["node_all"] / tot["node_all_n"])

def score_prediction(root, expected, ids=CASES):
    """Apply the frozen checkpoint selection metrics to a sealed validation replay."""
    parts=[]
    for cid in ids:
        print('metric case start',root.parent.parent.name,root.name,cid,flush=True)
        meta=read(prediction_record(root/cid))
        assert meta['checkpoint_sha256']==expected
        assert meta['count']==650 and meta['frame_step']==1
        t=Trajectories(cid,root/cid)
        assert t.surface[0].size==t.surface[1].size==7104
        near_sum=0.;near_n=0;all_sum=0.;all_n=0;rows=[]
        for frame in range(1,651):
            fem=t.fem(frame);pred=t.prediction(frame)
            d=np.linalg.norm(pred[0][:14208]-fem[0][:14208],axis=1)
            all_sum+=float(d.sum());all_n+=d.size
            gap=t.node_gaps(fem)
            for side in (0,1):
                section=slice(side*7104,(side+1)*7104)
                if gap[section].min()<=1e-4:
                    m=gap[section]<3e-3;near_sum+=float(d[section][m].sum());near_n+=int(m.sum())
            rows.append(dict(frame=frame,center_m=pred[1].tolist(),floor_m=float(t.floor_gap(pred,t.controls[frame-1,22]))))
        folder = DATA / "cases" / cid
        ref = dict(criteria=grasp_criteria(folder),
                   command_mean=np.load(folder / "base_command_xyz_m.npy").mean(1),
                   origin_center=t.poses[0, :3])
        result=task(rows,ref,1)
        truth=read(DATA/'cases'/cid/'source_metadata/outcome.json')['outcome']
        parts.append(dict(case=cid,near_sum=near_sum,near_n=near_n,all_sum=all_sum,all_n=all_n,
                          task=result,fem_outcome=truth,match=result['outcome']==truth))
        print('metric case done',root.parent.parent.name,root.name,cid,flush=True)
    near_count = sum(p["near_n"] for p in parts)
    return dict(outcomes=sum(p['match'] for p in parts),
             near_contact_node_error_mm=1000*sum(p['near_sum'] for p in parts)/near_count if near_count else None,
             all_node_error_mm=1000*sum(p['all_sum'] for p in parts)/sum(p['all_n'] for p in parts),cases=parts)

def score_root(root, digest, ids=CASES, extra=None):
    nodes = score_prediction(root, digest, ids)
    extra = extras(root, ids) if extra is None else extra
    pred, truth, groups = [], [], {}
    full_pred, full_truth = [], []
    net_y = []
    for cid in ids:
        force = np.load(root / cid / "force_on_sphere_N.npy")
        sofa = sofa_hold(cid, range(1, len(force) + 1))
        full_pred.append(force)
        full_truth.append(np.stack(list(sofa.values())))
        actual = np.stack([sofa[t] for t in HOLD])
        estimate = force[np.asarray(HOLD) - 1]
        truth.extend(actual.reshape(-1, 3))
        pred.extend(estimate.reshape(-1, 3))
        both = (np.linalg.norm(actual, axis=2) > 1e-6).all(1)
        if both.any():
            net_y.append(1e3 * estimate[both, :, 1].sum(1))
        for i, side in enumerate(SIDES):
            active = np.linalg.norm(actual[:, i], axis=1) > 1e-6
            if active.any():
                y = 1e3 * (estimate[active, i, 1] - actual[active, i, 1])
                x = 1e3 * (estimate[active, i, 0] - actual[active, i, 0])
                groups[f"{cid}/{side}"] = dict(n=int(active.sum()), mean_y_mN=float(y.mean()),
                                               mean_abs_y_mN=float(np.abs(y).mean()), mean_x_err_mN=float(x.mean()))
    hold = range_stats(pred, truth)
    pred, truth = np.asarray(pred), np.asarray(truth)
    contact = np.linalg.norm(truth, axis=1) > 1e-6
    hold["mean_abs_y_mN"] = float(1e3 * np.abs((pred - truth)[contact, 1]).mean()) if contact.any() else None
    hold["mean_vector_error_mN"] = float(1e3 * np.linalg.norm((pred - truth)[contact], axis=1).mean()) if contact.any() else None
    hold["mean_abs_net_y_on_sphere_mN"] = float(np.abs(np.concatenate(net_y)).mean()) if net_y else None
    return dict(hold=hold, full_trajectory=full_force_metrics(np.stack(full_pred), np.stack(full_truth)),
                outcomes=nodes["outcomes"], near_contact_node_error_mm=extra["near_contact_node_error_mm"],
                all_finger_node_error_mm=extra["all_node_error_mm"], near_face_gap_mae_um=extra["near_face_gap_mae_um"],
                groups=groups)
def score_cup(root, digest, ids):
    """Pool surface distances by node and grip errors by loaded finger-frame."""
    predicted, actual = [], []
    total = np.zeros(4)
    for cid in ids:
        folder = root / cid
        record = read(prediction_record(folder))
        if (record["case"] != cid or record["checkpoint_sha256"] != digest
                or record.get("contact_geometry") != "cup_point" or record["count"] != 650):
            raise ValueError(f"Expected a matching point-contact prediction for {cid}")
        case = DATA / "cases" / cid
        x = np.load(folder / "positions.npy", mmap_mode="r")
        force = np.load(folder / "force_on_sphere_N.npy")
        with np.load(case / "geometry.npz") as g:
            indices = [np.flatnonzero(g["body_id"] == j) for j in range(2)]
            surface = [g[f"{side}_surface_indices"] for side in SIDES]
        truth = [np.load(case / f"{side}_position_m.npy", mmap_mode="r") for side in SIDES]
        if force.shape != (650, 2, 3) or len(x) != 650 or not np.isfinite(force).all():
            raise ValueError(f"Invalid prediction arrays for {cid}")
        target = np.empty_like(force)
        for t, pair in sofa_contacts(cid, range(1, 651)):
            for j, contact in enumerate(pair):
                target[t-1, j] = contact["force_on_sphere_world_N"][:].sum(0)
                points = contact["opponent_point_m"][:]
                nodes = truth[j][t, surface[j]]
                dist = np.linalg.norm(x[t-1, indices[j]] - nodes, axis=1) * 1e6
                total[:2] += dist.sum(), len(dist)
                if len(points):
                    near = cKDTree(points).query(nodes)[0] <= .003
                    total[2:] += dist[near].sum(), near.sum()
        predicted.append(force)
        actual.append(target)
    pred, ref = np.stack(predicted), np.stack(actual)
    hold = range_stats(pred[:, 450:].reshape(-1, 3), ref[:, 450:].reshape(-1, 3))
    return dict(hold=hold, full_trajectory=full_force_metrics(pred, ref),
                surface_error_um=total[0]/total[1],
                near_contact_error_um=total[2]/total[3] if total[3] else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset-protocol", type=Path, help="Use the same validation_ids as replay")
    parser.add_argument("--split", choices=("validation", "test"), default="validation",
                        help="test scores the dataset manifest's test IDs")
    parser.add_argument("--extras-only", action="store_true",
                        help="Write only the face-gap/node extras to --output (no SOFA force files needed)")
    parser.add_argument("--device", default="cpu", help="Device for --extras-only, e.g. cuda")
    parser.add_argument("--extras", type=Path, help="Use extras precomputed by --extras-only for this replay")
    args = parser.parse_args()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.split == "test":
        ids = read(DATA / "manifest.json")["split"]["test"]
    else:
        ids = load_protocol(args.dataset_protocol)["validation_ids"] if args.dataset_protocol else CASES
    if args.extras_only:
        # Compute first: the output file appears only once it is complete.
        if args.output.exists():
            raise FileExistsError(args.output)
        saved = dict(predictions=str(args.predictions.resolve()), checkpoint_sha256=digest, device=args.device,
                     ids=ids, extras=extras(args.predictions, ids, args.device))
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(saved, stream, indent=2, allow_nan=False)
        raise SystemExit
    extra = None
    if args.extras:
        saved = read(args.extras)
        if (saved["checkpoint_sha256"] != digest or saved["ids"] != ids
                or Path(saved["predictions"]) != args.predictions.resolve()):
            raise ValueError("Precomputed extras belong to a different replay")
        extra = saved["extras"]
    if extra is None and read(prediction_record(args.predictions / ids[0])).get("contact_geometry") == "cup_point":
        metrics = score_cup(args.predictions, digest, ids)
    else:
        metrics = score_root(args.predictions, digest, ids, extra)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(dict(checkpoint_sha256=digest, trained=metrics), stream, indent=2, allow_nan=False)
