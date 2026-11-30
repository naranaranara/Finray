"""Pure split-GRIP inference: current geometry -> GNN -> rigid pose/history."""
from time import perf_counter
import torch
from pgr.data.grip import inputs, normalized_increment
from pgr.data.grip_rotation import GripRotationState, object_increment
from pgr.geometry.grip import build_contact_edges


def predict_step(model, problem, state, condition, normalization, timing=None):
    if problem.input_schema == 'finray_sofa_surface_v1':
        from pgr.inference_sofa import predict_step as predict_sofa_step
        return predict_sofa_step(model, problem, state, condition, normalization, timing)
    def stamp():
        if state.q.is_cuda:
            torch.cuda.synchronize(state.q.device)
        return perf_counter()

    begin = stamp() if timing is not None else None
    problem.validate()
    state.validate(len(problem.X))
    condition.validate(len(problem.X))
    normalization.validate()
    if (getattr(model, 'input_schema', None) != 'contact_prediction_v1'
            or condition.input_schema != model.input_schema
            or normalization.input_schema != model.input_schema
            or getattr(model, 'world_policy', None) != 'spatial_multibody_v1'):
        raise ValueError('Input/model/normalization schema mismatch')
    if getattr(model, 'output_mode', None) != 'incremental':
        raise ValueError('GRIP requires incremental displacement')
    if condition.fixed_mask[problem.body_id == 2].any():
        raise ValueError('GRIP SE3 bottle is free to move; partial fixed-node BC would break rigidity')
    xstd = normalization.values[1]
    world, info = build_contact_edges(state.q, problem.body_id, problem.world_radius, max_neighbors=32)
    after_graph = stamp() if timing is not None else None
    features, graph, reference, rotation, scale = inputs(problem, state, condition, normalization)
    output, pose = model(features, problem.mesh_edges, graph, world, reference)
    output = normalized_increment(output, normalization, rotation, scale)
    rigid_output, next_rotation = object_increment(pose, problem, state, rotation, scale, xstd[:3],
        reference_center=getattr(model, 'reference_center', False))
    output = output.clone()
    output[problem.body_id == 2] = rigid_output
    q = state.q + output * xstd[:3]
    q = torch.where(condition.fixed_mask, problem.X + condition.prescribed_u, q)
    # Original GRIP finite-difference and prescribed-boundary arithmetic.
    dt = condition.dt
    velocity = (q - state.q) / dt
    acceleration = torch.zeros_like(q)
    boundary_velocity = (q - state.q) / dt
    velocity = torch.where(condition.fixed_mask, boundary_velocity, velocity)
    acceleration = torch.where(condition.fixed_mask, torch.zeros_like(q), acceleration)
    if timing is not None:
        end = stamp()
        timing.update(graph_s=after_graph-begin, network_forward_s=end-after_graph,
            inference_total_s=end-begin, world_edges=int(info['edge_count']))
    return GripRotationState(q, velocity, acceleration, state.history, None, next_rotation)


@torch.no_grad()
def rollout(model, problem, initial_state, conditions, normalization):
    state = initial_state
    outputs = []
    for condition in conditions:
        state = predict_step(model, problem, state, condition, normalization)
        outputs.append(state)
    return outputs
