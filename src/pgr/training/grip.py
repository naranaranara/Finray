"""GRIP training: one loop for fresh training and exact Adam/sampler resume."""
from pathlib import Path
import copy
import hashlib
import json
import random
import time
import traceback
import torch
from pgr.data.grip import ensure_reference, load_dataset
from pgr.models.factory import create_model
from pgr.training.pushforward import sample_windows, transition_loss
from pgr.training.checkpoint import load, save, code_state, environment, parameter_digest
from pgr.evaluation.grip import evaluate, object_finger_metrics

ROOT = Path(__file__).resolve().parents[3]

def write(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def compact(value):
    return {k:v for k,v in value.items() if k not in ('rows','cases')}


def block_gradients(model):
    sums = {}
    for name, p in model.named_parameters():
        if name.startswith('processors.'):
            block = '.'.join(name.split('.')[:2])
        elif name.startswith('decoders.'):
            block = 'decoder_last' if '.lin_last.' in name else 'decoder_hidden'
        else:
            block = name.split('.')[0]
        value = float(p.grad.detach().double().square().sum()) if p.grad is not None else 0.
        sums[block] = sums.get(block, 0.) + value
    return {k: v**.5 for k, v in sums.items()}


def gradient_probe(model, data, norm, cfg):
    rows = []
    for case, step in ((0, 0), (0, min(10, len(data[0].conditions)-1))):
        t = data[case]
        ensure_reference(t, step)
        model.zero_grad(set_to_none=True)
        loss, _, pred = transition_loss(model, t, step, 0, norm,
            **{k: cfg[k] for k in ('lambda_position', 'lambda_prg', 'closing_weight')})
        sum(loss.values()).backward()
        inc = pred.q.detach() - t.states[step].q
        target = t.targets[step].next_q - t.states[step].q
        energy = float(inc.double().square().mean())
        rows.append(dict(case=t.problem.simulation_id, step=step,
            gradients=block_gradients(model), loss=float(sum(loss.values()).detach()),
            predicted_increment_rms_m=energy**.5,
            target_increment_rms_m=float(target.double().square().mean().sqrt()),
            common_translation_energy_fraction=float(inc.double().mean(0).square().mean()) / energy if energy else None))
    model.zero_grad(set_to_none=True)
    return rows


def kinematic_baselines(trajectories):
    rows = []
    for t in trajectories:
        for i, c in enumerate(t.conditions):
            s, y = t.states[i], t.targets[i].next_q
            rows.append(dict(copy=float(torch.linalg.vector_norm(s.q-y, dim=-1).mean()),
                velocity=float(torch.linalg.vector_norm(s.q+s.velocity*c.dt-y, dim=-1).mean())))
    return {k: sum(v[k] for v in rows)/len(rows) for k in ('copy', 'velocity')}


def initialize(cfg, normalization):
    """Fresh split model; existing checkpoints restore their explicit readout."""
    config = dict(kind=cfg.get('kind', 'grip_se3_increment'), input_schema='contact_prediction_v1',
        graph_dim=23, width=cfg['width'], rounds=cfg['rounds'],
        world_policy='spatial_multibody_v1', output_mode='incremental',
        output_init_gain=cfg['output_init_gain'], pose_init_gain=cfg['pose_init_gain'],
        use_reference_roles=True, processor_conditioning=True,
        coordinate_frame='hand', velocity_correction=False,
        grip_frame_output_version=1, grip_se3_version=1, rotation_state_version=1,
        object_pooling=cfg.get('object_pooling', 'split_spatial_contact_v1'))
    torch.manual_seed(cfg['seed'])
    return create_model(config, normalization).to(normalization.values[0].device)


def sampling_plan(trajectories, cfg, total_updates, previous_trace=(), previous_step=0):
    """Preserve the original sampler stream, including partial-epoch resumes."""
    if not trajectories or any(not t.conditions for t in trajectories):
        raise ValueError('Nonempty train trajectories required')
    if not 0 <= previous_step < total_updates or len(previous_trace) < previous_step:
        raise ValueError('Invalid continuation bounds/trace')
    rng = random.Random(cfg['seed'])
    windows = []
    while len(windows) < total_updates:
        windows.extend(sample_windows(trajectories, cfg['depths'], rng, cfg['q0_probability']))
    windows = windows[:total_updates]
    trace = [dict(case=i, simulation_id=trajectories[i].problem.simulation_id, start=s, prefix=q)
             for i, s, q in windows]
    if trace[:previous_step] != list(previous_trace[:previous_step]):
        raise ValueError('Parent trace does not match original sampler/seed/data')
    return windows, trace


def restore_adam(model, payload):
    state = payload.get('optimizer_state')
    if state is None:
        raise ValueError('Continuation requires saved Adam moments')
    cfg = payload['resolved_config']
    if len(state['param_groups']) != 1 or state['param_groups'][0]['lr'] != cfg['learning_rate']:
        raise ValueError('Unexpected Adam groups/learning rate')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    optimizer.load_state_dict(copy.deepcopy(state))
    if any(int(s['step'].item()) != payload['step'] for s in optimizer.state.values()):
        raise ValueError('Adam step does not match parent checkpoint')
    return optimizer


def train(output, *, config=None, checkpoint=None, total_updates=None, device='cpu'):
    """Train from a config or continue a saved model into a new output folder.

    Resume never replaces saved model settings with the current defaults. The
    original PGR loss, random pushforward and parameter ordering are retained.
    """
    if (config is None) == (checkpoint is None):
        raise ValueError('Supply exactly one config or checkpoint')
    output = Path(output).resolve()
    if ROOT not in output.parents:
        raise ValueError('Output must remain within project')
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    resuming = checkpoint is not None
    if resuming:
        checkpoint = Path(checkpoint).resolve()
        if ROOT not in checkpoint.parents:
            raise ValueError('Checkpoint must remain within project')
        model, norm, payload = load(checkpoint, device)
        if model.model_config['kind'] not in ('grip_se3_increment', 'grip_se3_reference_center'):
            raise ValueError('Continuation requires a supported SE3 GRIP model')
        cfg = dict(payload['resolved_config'])
        start_step = int(payload['step'])
        if total_updates is None or total_updates <= start_step:
            raise ValueError('total_updates must exceed the checkpoint step')
        previous_trace = json.loads((checkpoint.parent/'actual_sampling_trace.json').read_text())
    else:
        if total_updates is not None:
            raise ValueError('Fresh training uses updates from its config')
        cfg = json.loads(Path(config).read_text(encoding='utf8'))
        if any(k in cfg for k in ('matched_initial_checkpoint', 'matched_sampling_trace')):
            raise ValueError('Retired comparison-only initialization; use configs/grip.json')
        cfg.setdefault('object_pooling', 'split_spatial_contact_v1')
        start_step, previous_trace, total_updates = 0, [], cfg['updates']
    if total_updates < 1 or cfg['evaluate_every'] < 1:
        raise ValueError('Positive bounded update and evaluation counts required')
    data, current_norm, manifest, audit = load_dataset(ROOT/cfg['dataset'], device,
        **{k:cfg[k] for k in ('candidate_radius', 'pgr_radius', 'world_radius', 'collision_threshold')})
    if resuming:
        if not all(torch.equal(a,b) for a,b in zip(norm.values,current_norm.values)):
            raise ValueError('Normalization mismatch')
        optimizer = restore_adam(model, payload)
        cfg.update(updates=total_updates, continuation_checkpoint=str(checkpoint),
                   continuation_start_step=start_step)
    else:
        norm = current_norm
        model = initialize(cfg, norm)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    windows, trace = sampling_plan(data['train'], cfg, total_updates, previous_trace, start_step)
    epoch_size = sum(len(t.conditions) for t in data['train'])
    output.mkdir(parents=True, exist_ok=False)
    write(output/'resolved_config.json', cfg)
    write(output/'code.json', code_state())
    write(output/'environment.json', dict(**environment(), selected_device=device))
    write(output/'data_manifest.json', manifest)
    write(output/'normalization_audit.json', dict(**audit, values=[v.cpu().tolist() for v in norm.values]))
    write(output/'planned_sampling_trace.json', trace)
    if resuming:
        write(output/'resume_audit.json', dict(parent_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            parent_step=start_step, initial_model_sha256=parameter_digest(model), optimizer_restored=True,
            optimizer_steps=sorted(set(int(s['step']) for s in optimizer.state.values())),
            learning_rate=optimizer.param_groups[0]['lr'], sampler_prefix_exact=True,
            epoch_size=epoch_size, start_epoch=start_step/epoch_size, end_epoch=total_updates/epoch_size,
            expected_new_forwards=sum(1+x['prefix'] for x in trace[start_step:])))
        save(output/'resumed_initial.pt', model, norm, cfg, optimizer, start_step)
    else:
        write(output/'initialization.json', dict(seed=cfg['seed'], parameters=sum(p.numel() for p in model.parameters()),
            tensor_sha256=parameter_digest(model), source='standalone seeded initialization; no previous experiment required'))
        save(output/'initial.pt', model, norm, cfg, optimizer, 0)
        probe = gradient_probe(model, data['train'], norm, cfg)
        write(output/'gradient_initial.json', probe)
        if not all(r['gradients']['object_pose'] > 0 and r['gradients']['encode_nodal'] > 0 for r in probe):
            raise AssertionError('Pose and backbone must receive initial supervised gradients')
        write(output/'kinematic_baselines.json', kinematic_baselines(data['valid']))
        write(output/'initial_validation.json', evaluate(model, data['valid'], norm,
            failure_threshold_m=cfg['position_failure_threshold_m']))
    curve, log = [], []
    best, best_object = (float('inf'), None), (float('inf'), None)

    def assess(step, path):
        nonlocal best, best_object
        array = output/('validation_%06d.npz' % step)
        roll = evaluate(model, data['valid'], norm,
            failure_threshold_m=cfg['position_failure_threshold_m'], output_path=array)
        teacher = evaluate(model, data['valid'], norm, teacher_forced=True,
            failure_threshold_m=cfg['position_failure_threshold_m'])
        write(output/('validation_%06d.json' % step), roll)
        write(output/('teacher_%06d.json' % step), teacher)
        body = object_finger_metrics(data['valid'], array) if roll['complete'] else None
        curve.append(dict(update=step, epoch=step/epoch_size, checkpoint=str(path),
            rollout=compact(roll), teacher=compact(teacher), body=body))
        write(output/('curve_through_%06d.json' % step), curve)
        if roll['complete'] and roll['position_mean_m'] < best[0]:
            best = (roll['position_mean_m'], step)
        if body and body['object_mae_mm'] < best_object[0]:
            best_object = (body['object_mae_mm'], step)
        print(json.dumps(dict(update=step, rollout_mm=roll['position_mean_m']*1000 if roll['complete'] else None, body=body)), flush=True)

    if resuming:
        assess(start_step, checkpoint)
    began, completed, failure = time.perf_counter(), start_step, None
    try:
        for absolute in range(start_step+1, total_updates+1):
            case, start, depth = windows[absolute-1]
            trajectory = data['train'][case]
            tick = time.perf_counter()
            ensure_reference(trajectory, start+depth)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses, info, _ = transition_loss(model, trajectory, start, depth, norm,
                **{k:cfg[k] for k in ('lambda_position', 'lambda_prg', 'closing_weight')})
            total = sum(losses.values())
            if not torch.isfinite(total):
                raise FloatingPointError('Nonfinite loss')
            total.backward()
            gradient = block_gradients(model) if absolute in (1,20) or absolute % cfg['evaluate_every'] == 0 else None
            magnitude = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            if device.startswith('cuda'):
                torch.cuda.synchronize(device)
            completed = absolute
            log.append(dict(update=absolute, epoch=absolute/epoch_size, loss=float(total.detach()),
                gradient_norm=float(magnitude), block_gradients=gradient, elapsed_s=time.perf_counter()-tick, **info))
            if absolute % 100 == 0:
                print('update', absolute, 'epoch', round(absolute/epoch_size,3), 'loss', float(total.detach()), flush=True)
            if absolute % cfg['evaluate_every'] == 0 or absolute == total_updates:
                path = output/('update_%06d.pt' % absolute)
                save(path, model, norm, cfg, optimizer, absolute)
                write(output/('trace_through_%06d.json' % absolute), trace[:absolute])
                assess(absolute, path)
    except Exception as exc:
        failure = dict(updates_completed=completed, error=str(exc), traceback=traceback.format_exc())
        write(output/'failure.json', failure)
        save(output/'failed_state.pt', model, norm, cfg, optimizer, completed)
    write(output/'actual_sampling_trace.json', trace[:completed])
    write(output/'training_log.json', log)
    write(output/'learning_curve.json', curve)
    write(output/'outcome.json', dict(start_step=start_step, updates_completed=completed,
        total_updates=completed, new_updates=completed-start_step, epoch=completed/epoch_size,
        forward_transitions=sum(1+x['prefix'] for x in trace[:completed]),
        new_training_forwards=sum(1+x['prefix'] for x in trace[start_step:completed]),
        elapsed_s=time.perf_counter()-began, selected_update=best[1], minimum_object_update=best_object[1],
        selection_scope='current run only; prior results preserved separately', failure=failure))
    if failure:
        raise RuntimeError(failure['error'])
    print('Completed', output, flush=True)


