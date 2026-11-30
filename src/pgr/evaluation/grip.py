"""GRIP surface rollout metrics, including missing-step failures."""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from pgr.inference import predict_step



@torch.no_grad()
def evaluate(model, trajectories, normalization, teacher_forced=False,
             failure_threshold_m=.002, output_path=None):
    if failure_threshold_m <= 0 or not np.isfinite(failure_threshold_m):
        raise ValueError('Positive finite position threshold required')
    started = perf_counter()
    if model is not None:
        model.eval()
    rows, cases, arrays = [], [], {}
    expected = sum(len(t.conditions) for t in trajectories)
    for t in trajectories:
        state = t.initial.detached()
        body = t.problem.body_id
        object_edges = t.problem.mesh_edges[:,(body[t.problem.mesh_edges]==2).all(0)]
        ref_lengths = torch.linalg.vector_norm(t.problem.X[object_edges[0]]-t.problem.X[object_edges[1]],dim=-1)
        predictions, case_rows, error = [], [], None
        for step,condition in enumerate(t.conditions):
            if teacher_forced:
                state = t.states[step].detached()
            timing = {}
            try:
                if model is not None:
                    state = predict_step(model,t.problem,state,condition,normalization,timing).detached()
                if not torch.isfinite(state.q).all():
                    raise FloatingPointError('Nonfinite rollout coordinates')
                target = t.targets[step].next_q
                distance = torch.linalg.vector_norm(state.q-target,dim=-1)
                length = torch.linalg.vector_norm(state.q[object_edges[0]]-state.q[object_edges[1]],dim=-1)
                row = dict(simulation_id=t.problem.simulation_id,step=step+1,
                    position_mean_m=float(distance.mean()),position_p95_m=float(torch.quantile(distance,.95)),
                    failed=bool(distance.mean()>failure_threshold_m),
                    body_position_mean_m={str(int(b)):float(distance[body==b].mean()) for b in torch.unique(body)},
                    object_centroid_error_m=float(torch.linalg.vector_norm(state.q[body==2].mean(0)-target[body==2].mean(0))),
                    object_edge_length_rms_drift_m=float(torch.sqrt(((length-ref_lengths)**2).mean())),
                    **timing)
                rows.append(row);case_rows.append(row)
                predictions.append(state.q.cpu().numpy())
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                error = '%s: %s'%(type(exc).__name__,exc)
                break
        if predictions:
            arrays[t.problem.simulation_id] = np.stack(predictions)
        cases.append(dict(simulation_id=t.problem.simulation_id,expected=len(t.conditions),
            completed=len(case_rows),error=error,
            final_position_mean_m=case_rows[-1]['position_mean_m'] if len(case_rows)==len(t.conditions) else None,
            last_completed_position_mean_m=case_rows[-1]['position_mean_m'] if case_rows else None))
    completed=len(rows);missing=expected-completed
    result = dict(teacher_forced=teacher_forced,persistence=model is None,expected=expected,
        completed=completed,missing=missing,complete=completed==expected,
        position_mean_m=float(np.mean([r['position_mean_m'] for r in rows])) if rows else None,
        position_failure_threshold_m=failure_threshold_m,
        failed_transitions=sum(r['failed'] for r in rows)+missing,
        failure_fraction=(sum(r['failed'] for r in rows)+missing)/expected if expected else None,
        first_transition_mean_m=float(np.mean([r['position_mean_m'] for r in rows if r['step']==1])) if rows else None,
        first_five_mean_m=float(np.mean([r['position_mean_m'] for r in rows if r['step']<=5])) if rows else None,
        mean_inference_s=float(np.mean([r['inference_total_s'] for r in rows])) if model is not None and rows else None,
        object_edge_length_rms_drift_m=float(np.mean([r['object_edge_length_rms_drift_m'] for r in rows])) if rows else None,
        cases=cases,rows=rows,elapsed_s=perf_counter()-started,
        claim_scope='surface trajectory pilot; position threshold is not a grasp-success metric; nodal collision labels are not pair truth')
    if output_path is not None:
        with Path(output_path).open('xb') as handle:
            np.savez_compressed(handle,**arrays)
    return result


def object_finger_metrics(trajectories, path):
    """Offline diagnostic; never edits state, network or predictions."""
    arrays = np.load(path)
    object_errors, finger_errors, centers, residuals, gt_residuals = [], [], [], [], []
    for t in trajectories:
        body = t.problem.body_id.cpu().numpy()
        X = t.problem.X[body == 2].cpu().numpy().astype(float)
        x = X-X.mean(0)
        predicted = arrays[t.problem.simulation_id].astype(float)
        for i,q in enumerate(predicted):
            truth = t.targets[i].next_q.cpu().numpy().astype(float)
            error = np.linalg.norm(q-truth,axis=1)
            object_errors.extend(error[body == 2]);finger_errors.extend(error[body < 2])
            obj,gt = q[body == 2],truth[body == 2]
            centers.append(np.linalg.norm(obj.mean(0)-gt.mean(0)))
            for points,dest in ((obj,residuals),(gt,gt_residuals)):
                y = points-points.mean(0)
                u,_,vt = np.linalg.svd(x.T@y)
                R = u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
                dest.append(np.linalg.norm(x@R+points.mean(0)-points,axis=1).mean())
    return dict(object_mae_mm=float(np.mean(object_errors)*1000),
                finger_mae_mm=float(np.mean(finger_errors)*1000),
                object_centroid_mae_mm=float(np.mean(centers)*1000),
                object_nonrigid_residual_mm=float(np.mean(residuals)*1000),
                gt_nonrigid_residual_mm=float(np.mean(gt_residuals)*1000))
