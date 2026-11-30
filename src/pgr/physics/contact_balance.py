from dataclasses import dataclass
import math
import numbers

import torch

from pgr.physics.contact_constraints import ContactResiduals, contact_friction_residuals
from pgr.physics.corotated import qr_internal_force
from pgr.physics.inertia import tetrahedral_lumped_masses


@dataclass(frozen=True)
class DeformableStep:
    X: torch.Tensor                       # [N,3] fixed reference, m
    tetrahedra: torch.Tensor              # [T,4], original ordered QR topology
    q_previous: torch.Tensor              # [N,3] fixed previous positions, m
    velocity_previous: torch.Tensor       # [N,3] fixed previous velocities, m/s
    fixed_mask: torch.Tensor              # bool [N,3]
    prescribed_u: torch.Tensor            # [N,3] fixed next displacement from X
    density_kg_m3: object                  # fixed positive scalar or [T]
    young_pa: object                      # fixed positive scalar or [T]
    poisson: object                       # fixed scalar or [T]
    external_force_n: torch.Tensor        # [N,3] fixed loads EXCLUDING gravity/contact


@dataclass(frozen=True)
class SphereStep:
    center_previous: torch.Tensor         # [3] m
    rotation_previous: torch.Tensor       # [3,3] SO(3), local -> world
    velocity_previous: torch.Tensor       # [3] m/s, world
    omega_previous: torch.Tensor          # [3] rad/s, world
    mass_kg: float                        # positive, fixed
    radius_m: float                       # uniform solid sphere: I=2/5 m r^2
    external_force_n: torch.Tensor        # [3], excluding gravity/contact
    external_torque_nm: torch.Tensor      # [3], excluding contact


@dataclass(frozen=True)
class ContactStencil:
    # Support indexing: deformable nodes first, then prescribed support nodes.
    triangles: torch.Tensor               # int64 [C,3], same-body distinct nodes
    weights: torch.Tensor                 # [C,3] nonnegative, sum=1
    frames: torch.Tensor                  # [C,3,3], ROWS normal, tangent1, tangent2
    sphere_local_points: torch.Tensor     # [C,3] fixed material samples on sphere
    distance_m: object                    # fixed nonnegative scalar or [C]
    friction_coefficient: object          # fixed nonnegative scalar or [C]
    support_positions: torch.Tensor       # [S,3] fixed next prescribed positions, m
    support_velocities: torch.Tensor      # [S,3] fixed matching velocities, m/s
    body_id: torch.Tensor                 # int64 [N+S], disjoint dynamic/support IDs


@dataclass(frozen=True)
class BalanceScales:
    gap_m: float
    force_n: float
    velocity_m_s: float
    torque_nm: float
    rotation: float                       # dimensionless matrix-entry residual scale


@dataclass(frozen=True)
class ContactBalance:
    q_m: torch.Tensor
    velocity_m_s: torch.Tensor
    gap_m: torch.Tensor
    relative_velocity_local_m_s: torch.Tensor  # [C,3], normal/t1/t2
    opponent_points_m: torch.Tensor
    sphere_points_m: torch.Tensor
    contact_force_world_n: torch.Tensor         # [C,3], force ON sphere
    nodal_contact_force_n: torch.Tensor          # [N,3], force ON deformables
    support_contact_force_n: torch.Tensor        # [S,3], force ON supports
    sphere_contact_force_n: torch.Tensor         # [3]
    sphere_contact_torque_nm: torch.Tensor       # [3], about current center
    nodal_balance_n: torch.Tensor                # includes prescribed DOFs
    free_nodal_balance_n: torch.Tensor           # [number of free scalar DOFs]
    required_constraint_force_n: torch.Tensor    # [N,3], fixed DOFs only
    sphere_balance_n: torch.Tensor
    sphere_torque_balance_nm: torch.Tensor
    sphere_rotation_residual: torch.Tensor       # [3,3], kinematic consistency
    contact: ContactResiduals
    scales: BalanceScales

    def normalized_blocks(self):
        s = self.scales
        result = dict(deformable=self.free_nodal_balance_n / s.force_n,
                      sphere_translation=self.sphere_balance_n / s.force_n,
                      sphere_torque=self.sphere_torque_balance_nm / s.torque_nm,
                      sphere_rotation=self.sphere_rotation_residual / s.rotation,
                      contact_normal=self.contact.normal,
                      contact_friction=self.contact.friction)
        for value in result.values():
            if not torch.isfinite(value).all():
                raise ValueError('Nonfinite normalized balance; check scales')
        return result

    def mean_squared_terms(self):
        result = {}
        for name, value in self.normalized_blocks().items():
            squared = value.square()
            scalar = squared.mean() if squared.numel() else squared.sum()
            if not torch.isfinite(scalar):
                raise ValueError('Nonfinite squared balance; check scales')
            result[name] = scalar
        return result


def _scalar(x, name):
    if isinstance(x, bool) or not isinstance(x, numbers.Real) or not math.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be a positive finite fixed Python scalar')
    return float(x)


def _tensor(x, shape, like, name, fixed=False):
    if (not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype != like.dtype
            or x.device != like.device or not torch.isfinite(x).all()
            or (fixed and x.requires_grad)):
        raise ValueError(f'{name} must be finite {shape}, matching dtype/device' + (' and fixed' if fixed else ''))


def _indices(x, shape, like, name):
    if not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype != torch.int64 or x.device != like.device:
        raise ValueError(f'{name} must be int64 {shape} on the state device')


def _rotation(R, like, name, fixed=False):
    _tensor(R, (3, 3), like, name, fixed)
    tol = 2e-5 if like.dtype == torch.float32 else 1e-9
    if (not torch.allclose(R.T @ R, torch.eye(3, dtype=R.dtype, device=R.device), atol=tol, rtol=0)
            or not torch.isclose(torch.linalg.det(R), R.new_tensor(1.), atol=tol, rtol=0)):
        raise ValueError(f'{name} must be a proper rotation, not an unconstrained matrix')


def _skew(v):
    zero = v[0] * 0
    return torch.stack((zero, -v[2], v[1], v[2], zero, -v[0], -v[1], v[0], zero)).reshape(3, 3)


def contact_balance_residuals(predicted_q, sphere_center, sphere_rotation, sphere_omega,
                              lambda_n, *, deformable, sphere, contacts, dt_s,
                              gravity_m_s2, scales):
  
    qraw = predicted_q
    if (not isinstance(qraw, torch.Tensor) or qraw.ndim != 2 or qraw.shape[1] != 3
            or len(qraw) == 0 or qraw.dtype not in (torch.float32, torch.float64)):
        raise ValueError('predicted_q must be nonempty float32/float64 [N,3]')
    n = len(qraw)
    d, b, c = deformable, sphere, contacts
    for name in ('gap_m', 'force_n', 'velocity_m_s', 'torque_nm', 'rotation'):
        _scalar(getattr(scales, name), f'scales.{name}')
    dt = _scalar(dt_s, 'dt_s')
    mass = _scalar(b.mass_kg, 'sphere.mass_kg')
    radius = _scalar(b.radius_m, 'sphere.radius_m')
    _tensor(qraw, (n, 3), qraw, 'predicted_q')
    for name in ('X', 'q_previous', 'velocity_previous', 'prescribed_u', 'external_force_n'):
        _tensor(getattr(d, name), (n, 3), qraw, name, fixed=True)
    if (not isinstance(d.fixed_mask, torch.Tensor) or d.fixed_mask.shape != (n, 3)
            or d.fixed_mask.dtype != torch.bool or d.fixed_mask.device != qraw.device):
        raise ValueError('fixed_mask must be bool [N,3] on state device')
    _tensor(gravity_m_s2, (3,), qraw, 'gravity_m_s2', fixed=True)
    for name in ('center_previous', 'velocity_previous', 'omega_previous', 'external_force_n', 'external_torque_nm'):
        _tensor(getattr(b, name), (3,), qraw, 'sphere.' + name, fixed=True)
    _rotation(b.rotation_previous, qraw, 'sphere.rotation_previous', fixed=True)
    _tensor(sphere_center, (3,), qraw, 'sphere_center')
    _rotation(sphere_rotation, qraw, 'sphere_rotation')
    _tensor(sphere_omega, (3,), qraw, 'sphere_omega')
    if not isinstance(c.support_positions, torch.Tensor) or c.support_positions.ndim != 2:
        raise ValueError('support_positions must be [S,3], possibly empty')
    s = len(c.support_positions)
    _tensor(c.support_positions, (s, 3), qraw, 'support_positions', fixed=True)
    _tensor(c.support_velocities, (s, 3), qraw, 'support_velocities', fixed=True)
    if not isinstance(lambda_n, torch.Tensor) or lambda_n.ndim != 2:
        raise ValueError('lambda_n must be [C,3]')
    count = len(lambda_n)
    _tensor(lambda_n, (count, 3), qraw, 'lambda_n')
    _indices(c.triangles, (count, 3), qraw, 'triangles')
    if (c.triangles < 0).any() or (c.triangles >= n+s).any():
        raise ValueError('Contact triangle index out of support range')
    ordered = c.triangles.sort(dim=1).values
    if (ordered[:, 1:] == ordered[:, :-1]).any():
        raise ValueError('Contact triangles need three distinct nodes')
    _indices(c.body_id, (n+s,), qraw, 'body_id')
    if (c.body_id < 0).any() or not (c.body_id[c.triangles] == c.body_id[c.triangles[:, :1]]).all():
        raise ValueError('Contact triangles must stay within a nonnegative body ID')
    if torch.isin(c.body_id[:n], c.body_id[n:]).any():
        raise ValueError('Deformable and prescribed support body IDs must be disjoint')
    _tensor(c.weights, (count, 3), qraw, 'weights')
    tol = 2e-5 if qraw.dtype == torch.float32 else 1e-9
    if (c.weights < 0).any() or not torch.allclose(c.weights.sum(1), qraw.new_ones(count), atol=tol, rtol=0):
        raise ValueError('Barycentric weights must be nonnegative and sum to one')
    _tensor(c.frames, (count, 3, 3), qraw, 'frames')
    identity = torch.eye(3, dtype=qraw.dtype, device=qraw.device).expand(count, 3, 3)
    if not torch.allclose(c.frames @ c.frames.transpose(1, 2), identity, atol=tol, rtol=0):
        raise ValueError('Contact frames must have orthonormal rows n,t1,t2')
    _tensor(c.sphere_local_points, (count, 3), qraw, 'sphere_local_points', fixed=True)
    if not torch.allclose(c.sphere_local_points.norm(dim=1)/radius, qraw.new_ones(count), atol=tol, rtol=0):
        raise ValueError('Local sphere contact samples must lie on the declared radius')
    if isinstance(c.distance_m, torch.Tensor):
        distance = c.distance_m
        if distance.shape not in (torch.Size([]), torch.Size([count])):
            raise ValueError('distance_m must be scalar or [C]')
        _tensor(distance, distance.shape, qraw, 'distance_m', fixed=True)
    else:
        if isinstance(c.distance_m, bool) or not isinstance(c.distance_m, numbers.Real):
            raise ValueError('distance_m must be a fixed scalar or tensor')
        distance = qraw.new_tensor(c.distance_m)
    if not torch.isfinite(distance).all() or (distance < 0).any():
        raise ValueError('distance_m must be finite and nonnegative')

    # Existing QR and mass routines validate tetrahedral/material contracts.
    q = torch.where(d.fixed_mask, d.X+d.prescribed_u, qraw)
    nodal_mass = tetrahedral_lumped_masses(d.X, d.tetrahedra, d.density_kg_m3)
    internal = qr_internal_force(d.X, q, d.tetrahedra, d.young_pa, d.poisson)
    if not (c.body_id[d.tetrahedra] == c.body_id[d.tetrahedra[:, :1]]).all():
        raise ValueError('Tetrahedra must stay within a deformable body')
    velocity = (q-d.q_previous)/dt
    sphere_velocity = (sphere_center-b.center_previous)/dt
    support_q = torch.cat((q, c.support_positions))
    support_v = torch.cat((velocity, c.support_velocities))
    vertices = support_q[c.triangles]
    area_vector = torch.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0], dim=1)
    if (area_vector.norm(dim=1) <= 0).any():
        raise ValueError('Degenerate current contact triangle')
    opponent_points = (vertices*c.weights[:, :, None]).sum(1)
    opponent_velocity = (support_v[c.triangles]*c.weights[:, :, None]).sum(1)
    lever = c.sphere_local_points @ sphere_rotation.T
    sphere_points = sphere_center + lever
    point_velocity = sphere_velocity + torch.cross(sphere_omega.expand_as(lever), lever, dim=1)
    relative_local = torch.einsum('cij,cj->ci', c.frames, point_velocity-opponent_velocity)
    gap = ((sphere_points-opponent_points)*c.frames[:, 0]).sum(1)-distance
    law = contact_friction_residuals(gap, lambda_n[:, 0], lambda_n[:, 1:], relative_local[:, 1:],
                                     c.friction_coefficient, gap_scale_m=scales.gap_m,
                                     force_scale_n=scales.force_n, velocity_scale_m_s=scales.velocity_m_s)
    # Matrix-free J^T lambda; shared vertices accumulate contributions.
    force = torch.einsum('ci,cij->cj', lambda_n, c.frames)
    opposite = (-c.weights[:, :, None]*force[:, None, :]).reshape(-1, 3)
    support_load = qraw.new_zeros(n+s, 3).index_add(0, c.triangles.reshape(-1), opposite)
    sphere_force = force.sum(0)
    sphere_torque = torch.cross(lever, force, dim=1).sum(0)
    nodal_residual = (nodal_mass[:, None]*((velocity-d.velocity_previous)/dt-gravity_m_s2)
                      - internal - d.external_force_n - support_load[:n])
    sphere_residual = mass*((sphere_velocity-b.velocity_previous)/dt-gravity_m_s2)-b.external_force_n-sphere_force
    inertia = .4*mass*radius**2
    if not math.isfinite(inertia) or inertia <= 0:
        raise ValueError('Sphere inertia must be positive and finite')
    torque_residual = inertia*(sphere_omega-b.omega_previous)/dt-b.external_torque_nm-sphere_torque
    rotation_residual = sphere_rotation-torch.matrix_exp(_skew(dt*sphere_omega)) @ b.rotation_previous
    for value in (q, velocity, gap, relative_local, force, support_load, sphere_torque,
                  nodal_residual, sphere_residual, torque_residual, rotation_residual):
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite contact balance')
    return ContactBalance(q_m=q, velocity_m_s=velocity, gap_m=gap,
                          relative_velocity_local_m_s=relative_local,
                          opponent_points_m=opponent_points, sphere_points_m=sphere_points,
                          contact_force_world_n=force, nodal_contact_force_n=support_load[:n],
                          support_contact_force_n=support_load[n:], sphere_contact_force_n=sphere_force,
                          sphere_contact_torque_nm=sphere_torque, nodal_balance_n=nodal_residual,
                          free_nodal_balance_n=nodal_residual[~d.fixed_mask],
                          required_constraint_force_n=torch.where(d.fixed_mask, nodal_residual, torch.zeros_like(nodal_residual)),
                          sphere_balance_n=sphere_residual, sphere_torque_balance_nm=torque_residual,
                          sphere_rotation_residual=rotation_residual, contact=law, scales=scales)


if __name__ == '__main__':
    # A prescribed tetrahedron plus a separate plane and a sphere weighing 1 N.
    # All states and multipliers are specified analytically; nothing is fitted.
    def f(x): return torch.tensor(x, dtype=torch.float64)
    X = f([[0., 0., 0.], [-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
    zeros = torch.zeros_like(X)
    identity = torch.eye(3, dtype=X.dtype)
    d = DeformableStep(X=X, tetrahedra=torch.tensor([[0, 1, 2, 3]]),
                       q_previous=X.clone(), velocity_previous=zeros,
                       fixed_mask=torch.ones_like(X, dtype=torch.bool), prescribed_u=zeros,
                       density_kg_m3=2., young_pa=200., poisson=.3, external_force_n=zeros)
    center = f([1., .2, .3])
    sphere = SphereStep(center_previous=center, rotation_previous=identity,
                        velocity_previous=f([0., 0., 0.]), omega_previous=f([0., 0., 0.]),
                        mass_kg=.1, radius_m=1., external_force_n=f([0., 0., 0.]),
                        external_torque_nm=f([0., 0., 0.]))
    contacts = ContactStencil(triangles=torch.tensor([[4, 5, 6]]), weights=f([[.5, .2, .3]]),
                               frames=identity[None], sphere_local_points=f([[-1., 0., 0.]]),
                               distance_m=0., friction_coefficient=.3,
                               support_positions=f([[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
                               support_velocities=f([[0., 0., 0.]]*3), body_id=torch.tensor([0]*4+[1]*3))
    scales = BalanceScales(gap_m=.001, force_n=1., velocity_m_s=.1, torque_nm=.1, rotation=1.)
    for value in (.7, 1.):
        force = f([[value, 0., 0.]]).requires_grad_()
        result = contact_balance_residuals(X, center, identity, f([0., 0., 0.]), force,
                                            deformable=d, sphere=sphere, contacts=contacts, dt_s=.02,
                                            gravity_m_s2=f([-10., 0., 0.]), scales=scales)
        derivative = torch.autograd.grad((result.sphere_balance_n/scales.force_n).square().sum(), force)[0]
        print(dict(lambda_n=value, sphere_balance_n=result.sphere_balance_n.detach().tolist(),
                   contact_residual_squared=float(result.contact.mean_squared()),
                   derivative_wrt_lambda=derivative.tolist()))
