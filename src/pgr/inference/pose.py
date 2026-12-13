"""Rigid-sphere motion from the frame-zero state and learned pose residual."""
import torch
from pgr.data.grip_rotation import rotation_from_vector, validate_rotation


def _sphere_residual_prior(problem, state, sphere_nodes, dt):
    fixed = problem.X.index_select(0, sphere_nodes).double()
    points = state.q.index_select(0, sphere_nodes).double()
    velocity = state.velocity.index_select(0, sphere_nodes).double()
    validate_rotation(state.object_rotation)
    current = state.object_rotation.double()
    # Older hand-built problems use the sample centroid as their rigid origin.
    centroid = fixed.mean(0)
    origin = problem.contact_context.get('sphere_reference_center_m', centroid)
    offset = centroid - origin
    mean_point, mean_velocity = points.mean(0), velocity.mean(0)
    center = mean_point - current @ offset
    # Frame zero supplies instantaneous nodal velocities v + omega x r.
    lever = points - mean_point
    inertia = torch.eye(3, device=points.device, dtype=points.dtype)*lever.square().sum() - lever.T @ lever
    omega = torch.linalg.solve(inertia, torch.cross(lever, velocity-mean_velocity, dim=1).sum(0))
    increment = rotation_from_vector(dt * omega)
    center_step = dt * (mean_velocity - torch.linalg.cross(omega, current @ offset))
    return fixed - origin, increment, current, center + center_step


def _apply_sphere_residual(prior, pose, scale, dtype):
    relative, increment, current, center = prior
    rotation = rotation_from_vector(pose[3:].double()) @ increment @ current
    next_center = center + pose[:3].double() * scale
    return (relative @ rotation.T + next_center).to(dtype), rotation
