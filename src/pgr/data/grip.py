"""GRIP dataset and network inputs: loading, normalization and hand-frame features.

Input NPZ files are created by scripts/prepare_grip.py. H5 readers and physics
engines are not imported here. Recorded collision activity stays in trajectory
metadata, never ProblemSpec, State, StepCondition, or predictor arguments.
"""
from pathlib import Path
import hashlib
import json
from time import perf_counter
import numpy as np
import torch
from pgr.data.contracts import ProblemSpec, State, StepCondition, Targets, Normalization
from pgr.data.trajectory import Trajectory

SCHEMA = 'contact_prediction_v1'
NODE_DIM = 9
EDGE_DIM = 5
FEATURE_VERSION = 1
ROOT = Path(__file__).resolve().parents[3]


def local_dataset(path):
    path = Path(path).resolve()
    if ROOT not in path.parents:
        raise ValueError('GRIP data must reside inside this project')
    return path


def mesh_edges(faces):
    pairs = torch.cat((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    pairs = torch.unique(torch.sort(pairs,dim=1).values,dim=0)
    return torch.cat((pairs,pairs.flip(1))).T.contiguous()


def load_case(path, pose_id, device='cpu', candidate_radius=.02, pgr_radius=.005,
              world_radius=.005, collision_threshold=1e-8, expected_sha256=None):
    path = local_dataset(path)
    if expected_sha256 is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Prepared GRIP file hash mismatch')
    if not np.isfinite(collision_threshold) or collision_threshold < 0:
        raise ValueError('Invalid raw collision activity threshold')
    with np.load(path,allow_pickle=False) as a:
        q = torch.as_tensor(a['positions'].copy(),device=device,dtype=torch.float32)
        face = torch.as_tensor(a['faces'].copy(),device=device,dtype=torch.long)
        body = torch.as_tensor(a['body_id'].copy(),device=device,dtype=torch.long)
        graph = torch.as_tensor(a['controls'].copy(),device=device,dtype=torch.float32)
        magnitude = torch.as_tensor(a['collision_magnitude'].copy(),device=device,dtype=torch.float32)
    if q.ndim != 3 or q.shape[-1] != 3 or len(q) < 2 or not torch.isfinite(q).all():
        raise ValueError('Finite positions [frames,nodes,3] required')
    if magnitude.shape != q.shape[:2] or not torch.isfinite(magnitude).all() or (magnitude < 0).any():
        raise ValueError('Finite nonnegative nodal collision magnitudes required')
    if graph.shape != (len(q)-1,23) or not torch.isfinite(graph).all():
        raise ValueError('Expected 23 known graph conditions per transition')
    if set(torch.unique(body).tolist()) != {0,1,2}:
        raise ValueError('GRIP adapter requires left/right fingers and object IDs 0,1,2')
    edges = mesh_edges(face)
    problem = ProblemSpec('grip_bottle_pose_%03d'%pose_id,q[0].clone(),edges,face,body,world_radius,
        units='GRIP_m_frame',input_schema=SCHEMA,
        contact_context=dict(directed_pairs=[(0,2),(1,2)],candidate_radius=candidate_radius,pgr_radius=pgr_radius))
    problem.validate()
    history = torch.zeros_like(q)
    history[1:] = q[1:]-q[:-1]
    states = [State(q[i],history[i],torch.zeros_like(q[i])) for i in range(len(q))]
    fixed = torch.zeros_like(q[0],dtype=torch.bool)
    conditions = [StepCondition(graph[i],fixed,torch.zeros_like(q[0]),1.,input_schema=SCHEMA)
                  for i in range(len(q)-1)]
    targets = [Targets(q[i+1],torch.ones(len(q[0]),dtype=torch.bool,device=device)) for i in range(len(q)-1)]
    meta = dict(source=str(path.relative_to(ROOT)),pose_id=int(pose_id),
        contact_activity=(magnitude > collision_threshold),contact_eligible=body < 2,
        collision_threshold_raw=float(collision_threshold),label_kind='recorded_nodal_collision_activity',
        time_unit='frame',fixed_bc_available=False,rigid_object_enforced=False)
    return Trajectory(problem,states[0],conditions,states,targets,[None]*len(conditions),meta).validate()


def normalization_from_train(trajectories):
    if not trajectories:
        raise ValueError('Nonempty training set required for normalization')
    states = torch.cat([s.tensor().double() for t in trajectories for s in t.states])
    graphs = torch.stack([c.graph_features.double() for t in trajectories for c in t.conditions])
    xm, xs = states.mean(0), states.std(0,unbiased=False)
    gm, gs = graphs.mean(0), graphs.std(0,unbiased=False)
    # Constant/nearconstant input channels are explicitly marked and use unit
    # scale. No model-controlled scale or validation statistics are used.
    state_constant, graph_constant = xs < 1e-8, gs < 1e-8
    xs = torch.where(state_constant,torch.ones_like(xs),xs)
    gs = torch.where(graph_constant,torch.ones_like(gs),gs)
    values = [xm,xs,torch.zeros(3,device=xm.device),torch.ones(3,device=xm.device),gm,gs]
    norm = Normalization([v.float() for v in values],SCHEMA).validate()
    return norm,dict(train_ids=[t.problem.simulation_id for t in trajectories],
        constant_state_channels=torch.nonzero(state_constant).flatten().tolist(),
        constant_graph_channels=torch.nonzero(graph_constant).flatten().tolist(),
        constant_channel_scale=1.,statistics='population mean/std, train only')


def load_dataset(path, device='cpu', **geometry):
    path = local_dataset(path)
    manifest = json.loads((path/'manifest.json').read_text(encoding='utf8'))
    if manifest['schema'] != 'grip_surface_npz_v1' or manifest['time_unit'] != 'frame':
        raise ValueError('Unsupported GRIP manifest')
    splits = manifest['split']
    train_ids, valid_ids = splits['train'],splits['validation']
    if not train_ids or not valid_ids or set(train_ids)&set(valid_ids):
        raise ValueError('Nonempty, independent train/validation poses required')
    records = {r['pose_id']:r for r in manifest['cases']}
    data = {}
    for key,ids in [('train',train_ids),('valid',valid_ids)]:
        data[key] = [load_case(path/records[i]['file'],i,device,expected_sha256=records[i]['sha256'],**geometry) for i in ids]
    norm, audit = normalization_from_train(data['train'])
    return data,norm,manifest,audit


def partition_ids(manifest, partition):
    if partition not in ('valid', 'test'):
        raise ValueError('Choose valid or test')
    split = manifest['split']
    groups = [split[k] for k in ('train', 'validation', 'reserved')]
    if any(len(ids) != len(set(ids)) for ids in groups):
        raise ValueError('Duplicate IDs in dataset split')
    if any(set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i+1, 3)):
        raise ValueError('Train, validation and test splits must be disjoint')
    ids = split['reserved' if partition == 'test' else 'validation']
    records = [r['pose_id'] for r in manifest['cases']]
    if len(records) != len(set(records)) or not ids or not set(ids) <= set(records):
        raise ValueError('Nonempty partition with unique matching case records required')
    return list(ids)


def load_evaluation_data(config, norm, device, partition):
    folder = ROOT / config['dataset']
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf8'))
    ids = partition_ids(manifest, partition)
    geometry = {k: config[k] for k in ('candidate_radius', 'pgr_radius', 'world_radius', 'collision_threshold')}
    data, current_norm, _, _ = load_dataset(folder, device, **geometry)
    if not all(torch.equal(a, b) for a, b in zip(norm.values, current_norm.values)):
        raise ValueError('Dataset normalization differs from the checkpoint')
    if partition == 'valid':
        return data['valid'], manifest
    records = {r['pose_id']: r for r in manifest['cases']}
    trajectories = [load_case(folder / records[i]['file'], i, device,
        expected_sha256=records[i]['sha256'], **geometry) for i in ids]
    return trajectories, manifest


def ensure_reference(trajectory, step):
    if trajectory.references[step] is None:
        from pgr.geometry.grip import reference_cache
        begin=perf_counter()
        trajectory.references[step] = reference_cache(trajectory.problem,trajectory.states[step])
        trajectory.metadata['reference_cache_build_s']=trajectory.metadata.get('reference_cache_build_s',0.)+perf_counter()-begin
        trajectory.metadata['reference_cache_build_count']=trajectory.metadata.get('reference_cache_build_count',0)+1
    return trajectory.references[step]


# Network inputs: fixed reference roles/features, then hand-frame conversion.

def build_inputs(problem, state, condition, normalization):
    """Return one-hot roles, hand-local reference/displacement and mesh features.

    Lengths use the scalar RMS training position std. Edge stretch uses physical
    lengths. No target, contact label, future surface or reference-loss cache is
    accepted. Current geometry remains differentiable; X is not redefined.
    """
    if problem.input_schema != 'contact_prediction_v1' or problem.units != 'GRIP_m_frame':
        raise ValueError('GRIP reference inputs require the audited metre/frame schema')
    if condition.input_schema != problem.input_schema or normalization.input_schema != problem.input_schema:
        raise ValueError('GRIP feature schema mismatch')
    X, q, body, edge = problem.X, state.q, problem.body_id, problem.mesh_edges
    if X.shape != q.shape or not torch.isfinite(X).all() or not torch.isfinite(q).all():
        raise ValueError('Finite matching reference/current positions required')
    if body.dtype != torch.long or body.shape != (len(X),) or set(torch.unique(body).tolist()) != {0, 1, 2}:
        raise ValueError('Expected explicit left/right/object role IDs 0,1,2')
    if edge.ndim != 2 or edge.shape[0] != 2 or edge.shape[1] == 0:
        raise ValueError('Nonempty reference mesh edges required')
    if edge.dtype != torch.long or edge.min() < 0 or edge.max() >= len(X) or (body[edge[0]] != body[edge[1]]).any():
        raise ValueError('Invalid or cross-body reference mesh edge')
    raw = condition.graph_features
    if raw.shape != (23,) or not torch.isfinite(raw).all():
        raise ValueError('Expected finite GRIP graph23 controls')
    R, T = raw[10:19].reshape(3, 3), raw[7:10]
    eye = torch.eye(3, device=R.device, dtype=R.dtype)
    if not torch.allclose(R.T @ R, eye, atol=2e-5, rtol=0) or not torch.allclose(torch.linalg.det(R), R.new_tensor(1.), atol=2e-5, rtol=0):
        raise ValueError('Hand pose rotation must be proper orthonormal')
    std = normalization.values[1][:3]
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Positive finite training position scales required')
    scale = std.square().mean().sqrt()
    role = torch.nn.functional.one_hot(body, 3).to(dtype=q.dtype)
    reference = (X - T) @ R / scale
    displacement = (q - X) @ R / scale
    ref_delta = X[edge[0]] - X[edge[1]]
    ref_length = torch.linalg.vector_norm(ref_delta, dim=-1, keepdim=True)
    if not torch.isfinite(ref_length).all() or (ref_length <= 0).any():
        raise ValueError('Positive reference mesh-edge lengths required')
    current_length = torch.linalg.vector_norm(q[edge[0]] - q[edge[1]], dim=-1, keepdim=True)
    local_delta = ref_delta @ R / scale
    scalars = torch.cat((ref_length / scale, current_length / ref_length - 1.), dim=1)
    return dict(node=torch.cat((role, reference, displacement), dim=1),
                mesh_ji=torch.cat((local_delta, scalars), dim=1),
                mesh_ij=torch.cat((-local_delta, scalars), dim=1))


def inputs(problem, state, condition, normalization):
    if state.history != 'finite_difference':
        raise ValueError('GRIP requires finite-difference history')
    reference = build_inputs(problem, state, condition, normalization)
    _, xs, _, _, gm, gs = normalization.values
    raw = condition.graph_features
    R, T = raw[10:19].reshape(3, 3), raw[7:10]
    scales = torch.stack((xs[:3].square().mean().sqrt(), xs[3:6].square().mean().sqrt()))
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('Positive finite train-only GRIP scales required')
    graph = (raw - gm) / gs
    node = torch.cat(((state.q-T) @ R / scales[0], state.velocity @ R / scales[1]), 1)
    # World hand pose is used only for deterministic coordinate conversion.
    graph = torch.cat((graph[:7], torch.zeros_like(graph[7:19]), graph[19:]))
    return node, graph.reshape(1, -1).expand(len(state.q), -1), reference, R, scales[0]


def normalized_increment(output, normalization, rotation, position_scale):
    """Return global normalized displacement for the preserved BC/history code."""
    std = normalization.values[1][:3]
    return (output * position_scale) @ rotation.T / std
