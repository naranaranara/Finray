"""Local, lazy SOFA surface trajectories with explicit SI control semantics.

The source volume arrays and solver velocities are retained by prepare_sofa.py.
This adapter uses the existing surface/rigid PGR representation and original
finite-difference history. It does not import h5py or read any NAS path.
"""
from collections import OrderedDict
from pathlib import Path
import hashlib
import json
import os
import warnings
import numpy as np
import torch

from pgr.data.contracts import ProblemSpec, StepCondition, Targets, Normalization
from pgr.data.grip_rotation import GripRotationState
from pgr.data.trajectory import Trajectory

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = 'finray_sofa_surface_v1'
DATA_SCHEMA = 'finray_sofa_npy_v1'


def local_path(path):
    path = Path(path).resolve()
    dataset = Path(os.environ.get("FINRAY_DATA", ROOT / "data")).resolve()
    if ROOT not in path.parents and path != dataset and dataset not in path.parents:
        raise ValueError('Prepared SOFA data must be local to this project')
    return path


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def quaternion_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1] != 4 or not np.isfinite(q).all():
        raise ValueError('Finite xyzw quaternion required')
    if not np.allclose(np.linalg.norm(q, axis=-1), 1., rtol=0, atol=1e-6):
        raise ValueError('Non-unit source quaternion')
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


class LazyFrames:
    def __init__(self, count, get):
        self.count, self.get = count, get

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not isinstance(index, int) or not 0 <= index < self.count:
            raise IndexError(index)
        return self.get(index)

    def __iter__(self):
        for i in range(self.count):
            yield self[i]


class ReferenceSlots:
    """Keep a small device cache, optionally retaining each frozen frame in RAM."""
    def __init__(self, count, capacity=2, *, cache_on_cpu=False):
        self.count, self.capacity, self.cache = count, capacity, OrderedDict()
        self.host = {} if cache_on_cpu else None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        if index not in self.cache and self.host is not None and index in self.host:
            device, frozen = self.host[index]
            self._store_on_device(index, frozen.to(device))
        return self.cache.get(index)

    def __setitem__(self, index, value):
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self.host is not None:
            if value is None:
                self.host.pop(index, None)
            else:
                self.host[index] = (value.anchor_q.device, value.to('cpu'))
        self._store_on_device(index, value)

    def _store_on_device(self, index, value):
        self.cache[index] = value
        self.cache.move_to_end(index)
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)


class CaseArrays:
    def __init__(self, folder):
        self.folder = local_path(folder)
        self.record = json.loads((self.folder/'case.json').read_text(encoding='utf-8'))
        with np.load(self.folder/'geometry.npz', allow_pickle=False) as a:
            self.geometry = {k: a[k] for k in a.files}
        self.arrays = {name: np.load(self.folder/f'{name}.npy', mmap_mode='r', allow_pickle=False)
                      for name in ('left_position_m', 'right_position_m', 'left_velocity_m_s',
                                   'right_velocity_m_s', 'sphere_pose_xyz_xyzw',
                                   'sphere_twist_linear_angular', 'time_s', 'controls')}
        self.frames = len(self.arrays['time_s'])
        if self.frames != self.record['frames'] or self.arrays['controls'].shape != (self.frames-1, 23):
            raise ValueError('Prepared frame/control shape mismatch')

    def positions(self, index):
        a, g = self.arrays, self.geometry
        pose = a['sphere_pose_xyz_xyzw'][index]
        R = quaternion_matrix(pose[3:])
        return np.concatenate((a['left_position_m'][index, g['left_surface_indices']],
                               a['right_position_m'][index, g['right_surface_indices']],
                               g['sphere_local_m'] @ R.T + pose[:3])).astype(np.float32)

    def initial_velocity(self):
        a, g = self.arrays, self.geometry
        pose = a['sphere_pose_xyz_xyzw'][0]
        twist = a['sphere_twist_linear_angular'][0]
        offset = g['sphere_local_m'] @ quaternion_matrix(pose[3:]).T
        sphere = twist[:3] + np.cross(np.broadcast_to(twist[3:], offset.shape), offset)
        return np.concatenate((a['left_velocity_m_s'][0, g['left_surface_indices']],
                               a['right_velocity_m_s'][0, g['right_surface_indices']], sphere)).astype(np.float32)

    def state_arrays(self, index):
        q = self.positions(index)
        dt = float(self.record['dt_s'])
        velocity = (q-self.positions(index-1))/dt if index else self.initial_velocity()
        return q, velocity


def read_manifest(folder):
    folder = local_path(folder)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != DATA_SCHEMA or manifest.get('input_schema') != SCHEMA:
        raise ValueError('Unsupported SOFA dataset schema')
    split = manifest['split']
    records = {r['condition_id']: r for r in manifest['cases']}
    if len(records) != len(manifest['cases']):
        raise ValueError('Duplicate case records')
    all_ids, groups = set(), {}
    for partition in ('train', 'validation', 'test'):
        ids = split[partition]
        if len(set(ids)) != len(ids) or all_ids.intersection(ids) or not set(ids) <= set(records):
            raise ValueError('Invalid overlapping or missing split records')
        all_ids.update(ids)
        for cid in ids:
            row = records[cid]
            if row['split'] != partition or row['directory'] != f'cases/{cid}':
                raise ValueError('Case identity/split/directory mismatch')
            if cid not in manifest['planned_split'][partition] or cid in manifest['held_conditions']:
                raise ValueError('Case not admitted by its original split/hold')
            groups.setdefault(row['object_group'], set()).add(partition)
    if any(len(s) > 1 for s in groups.values()):
        raise ValueError('Object group crosses train/validation/test')
    return manifest


def load_case(folder, record, device='cpu', *, candidate_radius=.02, pgr_radius=.005, world_radius=.005,
              cache_references_on_cpu=False, physics_inputs=False):
    folder = local_path(folder)
    if record['directory'] != f"cases/{record['condition_id']}":
        raise ValueError('Invalid case directory')
    path = (folder/record['directory']).resolve()
    if folder not in path.parents:
        raise ValueError('Case escapes dataset root')
    raw = CaseArrays(path)
    if raw.record != record:
        raise ValueError('Case record differs from dataset manifest')
    return surface_trajectory(raw, device, candidate_radius, pgr_radius, world_radius,
                              cache_references_on_cpu, physics_inputs)


def surface_trajectory(raw, device, candidate_radius, pgr_radius, world_radius,
                       cache_references_on_cpu=False, physics_inputs=False):
    record, path = raw.record, raw.folder
    g = raw.geometry
    tensor = lambda a, dtype=torch.float32: torch.as_tensor(np.array(a, copy=True), device=device, dtype=dtype)
    problem = ProblemSpec(record['condition_id'], tensor(g['X']), tensor(g['mesh_edges'], torch.long),
                          tensor(g['faces'], torch.long), tensor(g['body_id'], torch.long), world_radius,
                          units='SOFA_m_s', input_schema=SCHEMA,
                          contact_context=dict(sphere_reference_center_m=tensor(g['sphere_initial_center_m'], torch.float64),
                                               directed_pairs=[(0, 2), (1, 2)],
                                               candidate_radius=candidate_radius, pgr_radius=pgr_radius))
    problem.validate()
    if physics_inputs:
        config = json.loads((path/'source_metadata/common_config.json').read_text(encoding='utf8'))
        material = config['effective_sofa_model']
        if config['sphere_inertia'] != 'isotropic sphere, I = (2/5) m r^2':
            raise ValueError('Unsupported sphere inertia convention')
        problem.contact_context['material'] = tensor([
            material['young_pa']/1e6, material['poisson'], config['material_density_kg_m3']/1000,
            material['effective_response_mu']['fingers'], material['effective_response_mu']['floor']])
    fixed = tensor(g['fixed_mask'], torch.bool)
    mask = torch.ones(len(problem.X), device=device, dtype=torch.bool)
    zero = torch.zeros_like(problem.X)
    rotation0 = g['sphere_initial_rotation']

    def state(index):
        q, velocity = raw.state_arrays(index)
        R = quaternion_matrix(raw.arrays['sphere_pose_xyz_xyzw'][index, 3:]) @ rotation0.T
        return GripRotationState(tensor(q), tensor(velocity), zero, 'finite_difference', None, tensor(R, torch.float64))

    def condition(index):
        control = tensor(raw.arrays['controls'][index])
        body_commands = torch.cat((control[9:15], control.new_zeros(3))).reshape(3, 3)
        prescribed = body_commands.index_select(0, problem.body_id)
        return StepCondition(control, fixed, prescribed, float(record['dt_s']), input_schema=SCHEMA)

    states = LazyFrames(raw.frames, state)
    conditions = LazyFrames(raw.frames-1, condition)
    targets = LazyFrames(raw.frames-1, lambda i: Targets(tensor(raw.positions(i+1)), mask))
    source_root = ROOT if ROOT in path.parents else Path(os.environ["FINRAY_DATA"]).resolve()
    metadata = dict(source=str(path.relative_to(source_root)), condition_id=record['condition_id'],
                    object_group=record['object_group'], split=record['split'], time_unit='s',
                    network_representation='surface', full_volume_retained=True,
                    fixed_bc_available=True, rigid_object_enforced=True,
                    physical_validation=record['physical_validation'], arrays=raw)
    return Trajectory(problem, states[0], conditions, states, targets,
                      ReferenceSlots(raw.frames-1, cache_on_cpu=cache_references_on_cpu), metadata).validate()


def verify_files(folder, manifest, ids):
    """Verify local content seals before training; never access source_archive."""
    folder = local_path(folder)
    records = {r['condition_id']: r for r in manifest['cases']}
    count = 0
    for cid in ids:
        record = records[cid]
        required = {'geometry.npz', 'controls.npy', 'time_s.npy', 'left_position_m.npy',
                    'right_position_m.npy', 'left_velocity_m_s.npy', 'right_velocity_m_s.npy',
                    'sphere_pose_xyz_xyzw.npy', 'sphere_twist_linear_angular.npy'}
        if not required <= set(record['files']):
            raise ValueError('Missing local content seals for required training arrays')
        case = (folder/record['directory']).resolve()
        if folder not in case.parents:
            raise ValueError('Case path escapes dataset')
        for name, expected in record['files'].items():
            path = (case/name).resolve()
            if case not in path.parents:
                raise ValueError(f'Local SOFA content seal mismatch: {cid}/{name}')
            if file_hash(path) != expected:
                # A fresh read can recover a transient local I/O discrepancy.
                # Every file must still produce its original sealed digest.
                if file_hash(path) != expected:
                    raise ValueError(f'Local SOFA content seal mismatch: {cid}/{name}')
                warnings.warn(f'Local SOFA content seal matched on reread: {cid}/{name}', RuntimeWarning, stacklevel=2)
            count += 1
    return dict(verified_cases=list(ids), verified_files=count)


def normalization_from_train(trajectories, *, measure_finger_residual=False):
    if not trajectories or any(t.metadata['split'] != 'train' for t in trajectories):
        raise ValueError('Only selected train trajectories may contribute statistics')
    count, mean, m2 = 0, np.zeros(6), np.zeros(6)
    residual_sum, residual_count = 0., 0
    graphs = []
    for trajectory in trajectories:
        raw = trajectory.metadata['arrays']
        dt = float(raw.record['dt_s'])
        if measure_finger_residual:
            free = (~raw.geometry['fixed_mask']) & (raw.geometry['body_id'] != 2)[:, None]
        previous = previous_v = None
        values = np.empty((6, len(trajectory.problem.X)), dtype=np.float64)
        for index in range(raw.frames):
            if index:
                q = raw.positions(index)
                v = (q-previous)/dt
            else:
                q, v = raw.state_arrays(0)
            if measure_finger_residual and index:
                residual = (q - (previous + dt*previous_v))[free].astype(np.float64)
                residual_sum += np.square(residual).sum()
                residual_count += residual.size
            previous, previous_v = q, v
            values[:3], values[3:] = q.T, v.T
            size, average = len(q), values.mean(axis=1)
            values -= average[:, None]
            centered = np.einsum('ij,ij->i', values, values)
            delta = average-mean
            total = count+size
            m2 += centered+delta**2*(count*size/total)
            mean += delta*(size/total)
            count = total
        graphs.append(np.asarray(raw.arrays['controls'], dtype=np.float32).astype(np.float64))
    # The three acceleration channels in this adapter are identically zero.
    mean = np.r_[mean, np.zeros(3)]
    std = np.r_[np.sqrt(np.maximum(m2/count, 0)), np.zeros(3)]
    graph = np.concatenate(graphs)
    gm, gs = graph.mean(0), graph.std(0)
    constant, graph_constant = std < 1e-8, gs < 1e-8
    std[constant], gs[graph_constant] = 1., 1.
    values = [mean, std, np.zeros(3), np.ones(3), gm, gs]
    normalization = Normalization([torch.tensor(x, dtype=torch.float32) for x in values], SCHEMA).validate()
    audit = dict(train_ids=[t.problem.simulation_id for t in trajectories],
                 state_samples=count, graph_samples=len(graph),
                 constant_state_channels=np.flatnonzero(constant).tolist(),
                 constant_graph_channels=np.flatnonzero(graph_constant).tolist(),
                 statistics='streamed population mean/std from selected train labels only')
    if measure_finger_residual:
        if not residual_count:
            raise ValueError('No free finger transitions for residual statistics')
        audit['finger_residual_rms'] = float(np.sqrt(residual_sum/residual_count))
    return normalization, audit


def load_dataset(folder, device='cpu', train_ids=None, verify=True, *, cache_train_references_on_cpu=False, **geometry):
    folder = local_path(folder)
    manifest = read_manifest(folder)
    ids = list(manifest['split']['train'] if train_ids is None else train_ids)
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(manifest['split']['train']):
        raise ValueError('Select unique available training condition IDs')
    records = {r['condition_id']: r for r in manifest['cases']}
    valid_ids = manifest['split']['validation']
    integrity = verify_files(folder, manifest, ids+valid_ids) if verify else {'verified_files': 0}
    data = {key: [load_case(folder, records[cid], device, **geometry,
                            cache_references_on_cpu=key == 'train' and cache_train_references_on_cpu)
                  for cid in selection]
            for key, selection in [('train', ids), ('valid', valid_ids)]}
    norm, audit = normalization_from_train(data['train'])
    return data, norm.to(device), manifest, dict(**audit, integrity=integrity)


def inputs(problem, state, condition, normalization):
    if (problem.input_schema != SCHEMA or normalization.input_schema != SCHEMA
            or condition.input_schema != SCHEMA or problem.units != 'SOFA_m_s'):
        raise ValueError('SOFA input schema mismatch')
    q, X, edge, body = state.q, problem.X, problem.mesh_edges, problem.body_id
    raw = condition.graph_features
    if raw.shape != (23,) or not torch.isfinite(raw).all():
        raise ValueError('Finite SOFA graph23 controls required')
    _, std, _, _, gm, gs = normalization.values
    position_scale = std[:3].square().mean().sqrt()
    velocity_scale = std[3:6].square().mean().sqrt()
    role = torch.nn.functional.one_hot(body, 3).to(q.dtype)
    reference_node = torch.cat((role, X/position_scale, (q-X)/position_scale), 1)
    delta = X[edge[0]]-X[edge[1]]
    length = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
    if not torch.isfinite(length).all() or (length <= 0).any():
        raise ValueError('Invalid fixed reference edges')
    current_length = torch.linalg.vector_norm(q[edge[0]]-q[edge[1]], dim=1, keepdim=True)
    scalars = torch.cat((length/position_scale, current_length/length-1), 1)
    reference = dict(node=reference_node, mesh_ji=torch.cat((delta/position_scale, scalars), 1),
                     mesh_ij=torch.cat((-delta/position_scale, scalars), 1))
    node = torch.cat((q/position_scale, state.velocity/velocity_scale), 1)
    graph = ((raw-gm)/gs).reshape(1, -1).expand(len(q), -1)
    return node, graph, reference, torch.eye(3, device=q.device, dtype=q.dtype), position_scale
