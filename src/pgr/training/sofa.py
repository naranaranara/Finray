"""Opt-in SOFA supervised training using the original PGR loss and sampler.

No physics teacher, grasp classifier, FEM generation, or test evaluation is
attached here. Train-only pilots use a fixed update budget, without selecting a
best checkpoint or reporting a validation score when validation is absent.
"""
from pathlib import Path
import json
import time
import torch

from pgr.data.sofa import ROOT, SCHEMA, load_dataset, file_hash
from pgr.data.grip import ensure_reference
from pgr.models.factory import create_model
from pgr.training.grip import sampling_plan, block_gradients, write
from pgr.training.pushforward import transition_loss
from pgr.training.checkpoint import save, parameter_digest, code_state, environment
from pgr.evaluation.grip import evaluate


def initialize(config, normalization):
    settings = dict(kind='finray_sofa_se3_increment', input_schema=SCHEMA,
                    graph_dim=23, width=config['width'], rounds=config['rounds'],
                    world_policy='spatial_multibody_v1', coordinate_frame='world',
                    output_mode='incremental', object_pooling='split_spatial_contact_v1',
                    output_init_gain=config['output_init_gain'], pose_init_gain=config['pose_init_gain'],
                    sofa_adapter_version=config.get('sofa_adapter_version', 2))
    torch.manual_seed(config['seed'])
    if settings['sofa_adapter_version'] == 3:
        settings['residual_scales'] = config['residual_scales']
    return create_model(settings, normalization).to(normalization.values[0].device)


def resolved_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    config.setdefault('sofa_adapter_version', 2)
    if config.get('dataset_kind') != 'finray_sofa_surface_v1' or config.get('allow_development_pilot') is not True:
        raise ValueError('Explicit SOFA development-pilot config required')
    if config.get('depths') != [0, 1, 3] or config.get('q0_probability') != .4:
        raise ValueError('This baseline retains the original [0,1,3]/0.4 pushforward protocol')
    for key in ('updates', 'evaluate_every', 'width', 'rounds'):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f'Positive integer {key} required')
    for key in ('learning_rate', 'gradient_clip', 'candidate_radius', 'pgr_radius', 'world_radius'):
        if not 0 < config[key] < float('inf'):
            raise ValueError(f'Positive finite {key} required')
    return config


def prepare_run(config_path, output, device, *, train_ids=None):
    output = Path(output).resolve()
    if ROOT not in output.parents or output.exists():
        raise ValueError('Use a new project-local output directory')
    config = resolved_config(config_path)
    if train_ids is not None:
        config['train_ids'] = list(train_ids)
    torch.set_num_threads(2)
    data, norm, manifest, audit = load_dataset(ROOT/config['dataset'], device,
        train_ids=config.get('train_ids'), verify=True,
        cache_train_references_on_cpu=config.get('cache_train_references_on_cpu', False),
        **{k: config[k] for k in ('candidate_radius', 'pgr_radius', 'world_radius')})
    config['prepared_manifest_sha256'] = file_hash(ROOT/config['dataset']/'manifest.json')
    output.mkdir(parents=True, exist_ok=False)
    write(output/'resolved_config.json', config)
    write(output/'data_manifest.json', manifest)
    write(output/'dataset_audit.json', dict(**audit,
        available_split_counts={k: len(v) for k,v in manifest['split'].items()},
        selected_train_count=len(data['train']), validation_count=len(data['valid']),
        cases=[dict(id=t.problem.simulation_id, frames=len(t.states), nodes=len(t.problem.X)) for t in data['train']],
        normalization=[v.cpu().tolist() for v in norm.values],
        test_labels_loaded=False, physical_convergence_verified=False,
        source_archive_used_at_runtime=False))
    return output, config, data, norm


def smoke(config_path, output, device='cpu', *, train_ids=None, start=250, prefix=1):
    """Bounded wiring check: gradients only, no optimizer or parameter update."""
    output, config, data, norm = prepare_run(config_path, output, device, train_ids=train_ids)
    model = initialize(config, norm)
    before = parameter_digest(model)
    trajectory = data['train'][0]
    if start < 0 or prefix < 0 or start+prefix >= len(trajectory.conditions):
        raise ValueError('Smoke window outside trajectory')
    ensure_reference(trajectory, start+prefix)
    model.zero_grad(set_to_none=True)
    losses, details, prediction = transition_loss(model, trajectory, start, prefix, norm,
        **{k: config[k] for k in ('lambda_position', 'lambda_prg', 'closing_weight')})
    total = sum(losses.values())
    if not torch.isfinite(total):
        raise FloatingPointError('Nonfinite integration-check loss')
    total.backward()
    gradients = block_gradients(model)
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite integration-check gradient')
    # Zero-initialized residual heads receive gradients before the backbone does.
    finger_block = 'decoder_last' if model.model_config['sofa_adapter_version'] >= 2 else 'encode_nodal'
    if gradients.get(finger_block, 0) <= 0 or gradients.get('object_pose', 0) <= 0:
        raise AssertionError('Both deformable and rigid readouts need gradients')
    condition = trajectory.conditions[start+prefix]
    fixed_error = float((prediction.q[condition.fixed_mask] -
                        (trajectory.problem.X+condition.prescribed_u)[condition.fixed_mask]).abs().max())
    if fixed_error != 0 or parameter_digest(model) != before:
        raise AssertionError('Boundary or no-update invariant violated')
    result = dict(mode='forward_backward_connection_check', case=trajectory.problem.simulation_id,
                  start=start, prefix=prefix, loss=float(total.detach()), gradients=gradients,
                  fixed_boundary_error_m=fixed_error, parameters_unchanged=True,
                  optimizer_updates=0, test_evaluations=0, **details)
    write(output/'smoke.json', result)
    model.zero_grad(set_to_none=True)
    return result


def train(config_path, output, device='cpu'):
    output, config, data, norm = prepare_run(config_path, output, device)
    if not data['valid'] and config.get('allow_training_without_validation') is not True:
        raise ValueError('Validation is absent; fixed-budget train-only mode must be explicit')
    model = initialize(config, norm)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    windows, trace = sampling_plan(data['train'], config, config['updates'])
    write(output/'code.json', code_state())
    write(output/'environment.json', dict(**environment(), selected_device=device))
    write(output/'planned_sampling_trace.json', trace)
    save(output/'initial.pt', model, norm, config, optimizer, 0)
    began, completed, log, curve = time.perf_counter(), 0, [], []
    try:
        for update, (case, start, prefix) in enumerate(windows, 1):
            trajectory = data['train'][case]
            ensure_reference(trajectory, start+prefix)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses, details, _ = transition_loss(model, trajectory, start, prefix, norm,
                **{k: config[k] for k in ('lambda_position', 'lambda_prg', 'closing_weight')})
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite supervised loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            completed = update
            log.append(dict(update=update, loss=float(loss.detach()), gradient_norm=float(grad), **details))
            if update % config['evaluate_every'] == 0 or update == config['updates']:
                save(output/f'update_{update:06d}.pt', model, norm, config, optimizer, update)
                if data['valid']:
                    metrics = evaluate(model, data['valid'], norm,
                                       failure_threshold_m=config['position_failure_threshold_m'])
                    write(output/f'validation_{update:06d}.json', metrics)
                    curve.append(dict(update=update, complete=metrics['complete'], position_mean_m=metrics['position_mean_m']))
                print(json.dumps(dict(update=update, loss=float(loss.detach()), validation_available=bool(data['valid']))), flush=True)
    finally:
        write(output/'actual_sampling_trace.json', trace[:completed])
        write(output/'training_log.json', log)
        write(output/'validation_curve.json', curve)
        write(output/'outcome.json', dict(updates_completed=completed, planned_updates=config['updates'],
            complete=completed == config['updates'], elapsed_s=time.perf_counter()-began,
            validation_available=bool(data['valid']), checkpoint_selection='none; fixed update budget',
            test_evaluations=0, grasp_classification=False, physics_teacher=False,
            claim_scope='SOFA development-pilot surface/rigid supervised baseline; no physical validation claim'))

