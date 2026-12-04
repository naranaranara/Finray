"""SOFA surface prediction with known SI boundary commands, no solver calls."""
from time import perf_counter
import torch
from pgr.data.sofa import SCHEMA, inputs
from pgr.data.grip import normalized_increment
from pgr.data.grip_rotation import (GripRotationState, cloud_rotation, current_rotation,
                                    object_increment, rotation_from_vector)
from pgr.geometry.grip import build_contact_edges


def _sphere_residual_step(problem, state, condition, pose, scale, sphere_nodes):
    """Extrapolate physical center and world rotation, then apply the learned residual."""
    prior = _sphere_residual_prior(problem, state, sphere_nodes, condition.dt, condition.graph_features[0] == 0)
    return _apply_sphere_residual(prior, pose, scale, state.q.dtype)


def _sphere_residual_prior(problem, state, sphere_nodes, dt, frame_zero):
    fixed = problem.X.index_select(0, sphere_nodes).double()
    points = state.q.index_select(0, sphere_nodes).double()
    velocity = state.velocity.index_select(0, sphere_nodes).double()
    current = current_rotation(problem, state)
    # Older hand-built problems use the sample centroid as their rigid origin.
    centroid = fixed.mean(0)
    origin = problem.contact_context.get('sphere_reference_center_m', centroid)
    offset = centroid - origin
    mean_point, mean_velocity = points.mean(0), velocity.mean(0)
    center = mean_point - current @ offset
    if frame_zero:
        # Frame zero supplies instantaneous nodal velocities v + omega x r.
        lever = points - mean_point
        inertia = torch.eye(3, device=points.device, dtype=points.dtype)*lever.square().sum() - lever.T @ lever
        omega = torch.linalg.solve(inertia, torch.cross(lever, velocity-mean_velocity, dim=1).sum(0))
        increment = rotation_from_vector(dt * omega)
        center_step = dt * (mean_velocity - torch.linalg.cross(omega, current @ offset))
    else:
        # SOFA histories use fixed-dt chord velocities, including after a projection.
        previous_points = points - dt * velocity
        increment = cloud_rotation(previous_points, points)
        previous = increment.T @ current
        center_step = dt * mean_velocity - (current-previous) @ offset
    return fixed - origin, increment, current, center + center_step


def _apply_sphere_residual(prior, pose, scale, dtype):
    relative, increment, current, center = prior
    rotation = rotation_from_vector(pose[3:].double()) @ increment @ current
    next_center = center + pose[:3].double() * scale
    return (relative @ rotation.T + next_center).to(dtype), rotation


def predict_step(model, problem, state, condition, normalization, timing=None):
    def stamp():
        if state.q.is_cuda:
            torch.cuda.synchronize(state.q.device)
        return perf_counter()

    begin = stamp() if timing is not None else None
    problem.validate()
    state.validate(len(problem.X))
    condition.validate(len(problem.X))
    normalization.validate()
    if (getattr(model, 'input_schema', None) != SCHEMA or normalization.input_schema != SCHEMA
            or condition.input_schema != SCHEMA or getattr(model, 'world_policy', None) != 'spatial_multibody_v1'
            or getattr(model, 'output_mode', None) != 'incremental'):
        raise ValueError('SOFA model/input/normalization mismatch')
    sphere_nodes = (problem.body_id == 2).nonzero(as_tuple=True)[0]
    if condition.fixed_mask.index_select(0, sphere_nodes).any():
        raise ValueError('The sphere must remain a free rigid body')
    raw = condition.graph_features
    if (raw.shape != (23,) or abs(float(raw[2])-condition.dt) > 1e-8
            or abs(float(raw[1]-raw[0]-raw[2])) > 2e-6):
        raise ValueError('SOFA graph time and integration interval disagree')
    for side in (0, 1):
        mask = condition.fixed_mask & (problem.body_id == side)[:, None]
        expected = raw[9+side*3:12+side*3]
        if ((condition.prescribed_u != expected) & mask).any():
            raise ValueError('Prescribed boundary differs from the known next base command')
    world, info = build_contact_edges(state.q, problem.body_id, problem.world_radius, max_neighbors=32)
    after_graph = stamp() if timing is not None else None
    features, graph, reference, rotation, scale = inputs(problem, state, condition, normalization)
    if getattr(model, 'rigid_decoder_conditioned', False):
        context = (problem.contact_context or {}).get('rigid_decoder_condition')
        if (not isinstance(context, torch.Tensor) or context.shape != (3,)
                or context.device != features.device or context.dtype != features.dtype
                or not torch.isfinite(context).all()):
            raise ValueError('Expected three finite SOFA rigid Decoder conditions on the input device')
        reference['rigid_decoder_condition'] = context
    if getattr(model, 'world_gap_conditioned', False):
        gaps = (problem.contact_context or {}).get('world_nominal_gaps')
        expected = len(problem.X) if model.world_gap_local else 2
        if (not isinstance(gaps, torch.Tensor) or gaps.shape != (expected,)
                or gaps.device != features.device or gaps.dtype != features.dtype
                or not torch.isfinite(gaps).all()):
            raise ValueError('Expected finite per-finger or per-node SOFA world-edge gaps on the input device')
        reference['world_nominal_gaps'] = gaps
    if getattr(model, 'world_face_kinematics', False):
        face_state = (problem.contact_context or {}).get('world_face_kinematics')
        if (not isinstance(face_state, torch.Tensor) or face_state.shape != (len(problem.X), 2)
                or face_state.device != features.device or face_state.dtype != features.dtype
                or not torch.isfinite(face_state).all()):
            raise ValueError('Expected finite per-node face gap and gap rate on the input device')
        reference['world_face_kinematics'] = face_state
    version = getattr(model, 'model_config', {}).get('sofa_adapter_version', 1)
    if version == 3:
        from pgr.geometry.sofa import contact_features
        reference['contact_physics'] = contact_features(problem, state, condition, sphere_nodes)
    output, pose = model(features, problem.mesh_edges, graph, world, reference)
    if version in (2, 3):
        finger_scale, center_scale = scale, scale
        if version == 3:
            finger_scale, center_scale, radians = model.model_config['residual_scales']
            pose = torch.cat((pose[:3], pose[3:]*radians))
        q = (state.q + condition.dt * state.velocity) + output * finger_scale
        sphere, next_rotation = _sphere_residual_step(problem, state, condition, pose, center_scale, sphere_nodes)
        q.index_copy_(0, sphere_nodes, sphere)
    else:
        output = normalized_increment(output, normalization, rotation, scale)
        rigid, next_rotation = object_increment(pose, problem, state, rotation, scale, normalization.values[1][:3])
        output = output.clone()
        output[problem.body_id == 2] = rigid
        q = state.q + output * normalization.values[1][:3]
    q = torch.where(condition.fixed_mask, problem.X + condition.prescribed_u, q)
    velocity = (q-state.q)/condition.dt
    acceleration = torch.zeros_like(q)
    if timing is not None:
        end = stamp()
        timing.update(graph_s=after_graph-begin, network_forward_s=end-after_graph,
                      inference_total_s=end-begin, world_edges=int(info['edge_count']))
    return GripRotationState(q, velocity, acceleration, state.history, None, next_rotation)
