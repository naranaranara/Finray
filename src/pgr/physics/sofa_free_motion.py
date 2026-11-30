"""Contact-free Euler/QR step from known state, with a reusable sparse response.

CPU float64 reference implementation; no SOFA, recorded arrays, optimizer or
trajectory generation. The factorization belongs to ONE frozen previous state.
Positive K denotes elastic stiffness, not the nonlinear force Jacobian.
"""
from dataclasses import dataclass
import copy

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu

from pgr.physics.contact_balance import DeformableStep, SphereStep, _tensor, _rotation, _scalar
from pgr.physics.corotated import qr_internal_force, _qr_frame, _material
from pgr.physics.inertia import tetrahedral_lumped_masses


class StiffnessAssemblyPlan:
    """CSR entry for every local (node, axis, node, axis) in a fixed volume mesh."""

    def __init__(self, tetrahedra, node_count):
        if (tetrahedra.device.type != 'cpu' or tetrahedra.dtype != torch.int64
                or tetrahedra.ndim != 2 or tetrahedra.shape[1] != 4 or not len(tetrahedra)):
            raise ValueError('Expected nonempty CPU int64 tetrahedra [T,4]')
        if node_count <= 0 or tetrahedra.min() < 0 or tetrahedra.max() >= node_count:
            raise ValueError('Invalid stiffness assembly node indices')
        self._tetrahedra = tetrahedra.clone()
        self._ndof = 3*node_count
        dofs = (3*tetrahedra.numpy()[:, :, None] + np.arange(3)).reshape(-1, 12)
        keys = dofs[:, :, None]*self._ndof + dofs[:, None, :]
        entries, inverse = np.unique(keys.ravel(), return_inverse=True)
        self._slots = inverse.ravel()
        row_counts = np.bincount(entries // self._ndof, minlength=self._ndof)
        dtype = np.int32 if max(len(entries), self._ndof) <= np.iinfo(np.int32).max else np.int64
        self._indices = (entries % self._ndof).astype(dtype)
        self._indptr = np.empty(self._ndof + 1, dtype=dtype)
        self._indptr[0] = 0
        np.cumsum(row_counts, out=self._indptr[1:])

    def check_mesh(self, tetrahedra, node_count):
        if 3*node_count != self._ndof or not torch.equal(tetrahedra, self._tetrahedra):
            raise ValueError('Stiffness assembly plan does not match the ordered volume mesh')

    def assemble(self, values):
        data = np.bincount(self._slots, weights=values, minlength=len(self._indices))
        # Zero elimination may compact both index arrays in place.
        return sparse.csr_matrix((data, self._indices.copy(), self._indptr.copy()),
                                 shape=(self._ndof, self._ndof))


def assemble_frozen_stiffness(d: DeformableStep, *, chunk_size=2048, assembly_plan=None):
    """Sparse positive QR K, with the same ordered rest gradients as the force.

    Assemble 12x12 element blocks, never a dense global matrix. Keep frame
    rotations fixed at q_previous. qr_internal_force validates mesh/material.
    """
    X, q, t = d.X, d.q_previous, d.tetrahedra
    if X.device.type != 'cpu' or X.dtype != torch.float64:
        raise ValueError('Sparse reference free motion requires CPU float64')
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError('Positive integer element chunk size required')
    _tensor(q, X.shape, X, 'q_previous', fixed=True)
    force = qr_internal_force(X, q, t, d.young_pa, d.poisson).detach()
    E = _material(d.young_pa, 'young_pa', X, len(t)).expand(len(t))
    nu = _material(d.poisson, 'poisson', X, len(t)).expand(len(t))
    mu, lam = E/(2*(1+nu)), E*nu/((1+nu)*(1-2*nu))
    rows, cols, values = [], [], []
    if assembly_plan is not None:
        assembly_plan.check_mesh(t, len(X))
        packed = np.empty((len(t), 144), dtype=np.float64)
    eye = torch.eye(3, dtype=X.dtype)
    mask = X.new_tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
    with torch.no_grad():
        for start in range(0, len(t), chunk_size):
            end = min(start+chunk_size, len(t)); nodes = t[start:end]
            rest = X[nodes]
            R0, R = _qr_frame(rest), _qr_frame(q[nodes])
            local = ((rest-rest[:, :1])@R0.transpose(1, 2))*mask
            inv = torch.linalg.inv(local[:, 1:].transpose(1, 2))
            grad = torch.cat((-inv.sum(1, keepdim=True), inv), 1)@R
            volume = torch.linalg.det((rest[:, 1:]-rest[:, :1]).transpose(1, 2))/6
            outer = torch.einsum('tia,tjb->tiajb', grad, grad)
            cross = torch.einsum('tib,tja->tiajb', grad, grad)
            dot = torch.einsum('tic,tjc,ab->tiajb', grad, grad, eye)
            blocks = volume[:, None, None, None, None]*(
                lam[start:end, None, None, None, None]*outer
                + mu[start:end, None, None, None, None]*(cross+dot))
            if assembly_plan is not None:
                packed[start:end] = blocks.reshape(-1, 144).numpy()
                continue
            dofs = (3*nodes[:, :, None]+torch.arange(3)).reshape(-1, 12).numpy()
            rows.append(np.broadcast_to(dofs[:, :, None], (len(nodes), 12, 12)).ravel().copy())
            cols.append(np.broadcast_to(dofs[:, None, :], (len(nodes), 12, 12)).ravel().copy())
            values.append(blocks.reshape(-1).numpy().copy())
    K = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(X.numel(), X.numel())).tocsr() if assembly_plan is None else assembly_plan.assemble(packed.ravel())
    K.sum_duplicates(); K.eliminate_zeros()
    if not np.isfinite(K.data).all():
        raise ValueError('Nonfinite assembled stiffness')
    return K, force


@dataclass(frozen=True)
class FreeMotion:
    solve_velocity_m_s: torch.Tensor     # before FreeMotionAnimationLoop response projection
    velocity_m_s: torch.Tensor           # fixed DOFs zero after response projection
    position_m: torch.Tensor             # q0+h*projected free velocity, NOT final prescribed q
    sphere_center_m: torch.Tensor
    sphere_twist: torch.Tensor           # world linear/angular free velocity
    linear_system_residual_max_ns: float
    momentum_residual_max_n: float


class FreeMotionSystem:
    """A=M+h²K; prescribed increments are zero, previous clamp velocity remains.

    The free velocity used by contact is projected to zero on prescribed DOFs,
    matching POS_AND_VEL FreeMotionAnimationLoop. Final prescribed q is applied
    later by the existing balance evaluator. These three states are distinct.
    """
    def __init__(self, deformable, sphere, gravity_m_s2, dt_s, *,
                 solve_rtol=1e-10, solve_atol=1e-13, assembly_plan=None):
        if not isinstance(deformable, DeformableStep) or not isinstance(sphere, SphereStep):
            raise ValueError('Explicit deformable and sphere step contracts required')
        self.deformable, self.sphere = copy.deepcopy(deformable), copy.deepcopy(sphere)
        d, b = self.deformable, self.sphere
        X = d.X
        if X.device.type != 'cpu' or X.dtype != torch.float64:
            raise ValueError('Sparse reference free motion requires CPU float64')
        for name in ('X', 'q_previous', 'velocity_previous', 'prescribed_u', 'external_force_n'):
            _tensor(getattr(d, name), X.shape, X, name, fixed=True)
        if d.fixed_mask.dtype != torch.bool or d.fixed_mask.shape != X.shape or d.fixed_mask.device != X.device:
            raise ValueError('fixed_mask must be bool [N,3] matching X')
        _tensor(gravity_m_s2, (3,), X, 'gravity', fixed=True)
        for name in ('center_previous', 'velocity_previous', 'omega_previous', 'external_force_n', 'external_torque_nm'):
            _tensor(getattr(b, name), (3,), X, name, fixed=True)
        _rotation(b.rotation_previous, X, 'sphere rotation', fixed=True)
        self.h = _scalar(dt_s, 'dt_s')
        self.mass = _scalar(b.mass_kg, 'sphere mass')
        self.inertia = .4*self.mass*_scalar(b.radius_m, 'sphere radius')**2
        self.gravity = gravity_m_s2.clone()
        self.rtol = _scalar(solve_rtol, 'solve_rtol')
        self.atol = _scalar(solve_atol, 'solve_atol')
        self.K, self.force0 = assemble_frozen_stiffness(d, assembly_plan=assembly_plan)
        self.nodal_mass = tetrahedral_lumped_masses(d.X, d.tetrahedra, d.density_kg_m3)
        self.mass_dofs = self.nodal_mass.repeat_interleave(3).numpy()
        self.free = np.flatnonzero(~d.fixed_mask.numpy().ravel())
        self.A = (sparse.diags(self.mass_dofs)+self.h**2*self.K).tocsr()
        self.Aff = self.A[self.free][:, self.free].tocsc()
        self.factor = splu(self.Aff) if len(self.free) else None

    def solve_response(self, rhs):
        """A_ff^-1 rhs on free DOFs; zero fixed response, including multiple RHS.

        RHS is a full mechanical vector/matrix in N*s. Its solution is a
        velocity increment. This is a linear solve, never a contact solve.
        """
        rhs = np.asarray(rhs, dtype=np.float64)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != len(self.mass_dofs) or not np.isfinite(rhs).all():
            raise ValueError('Finite full-DOF RHS vector or matrix required')
        result = np.zeros_like(rhs)
        if len(self.free) and rhs.size:
            result[self.free] = self.factor.solve(rhs[self.free])
            residual = self.Aff@result[self.free]-rhs[self.free]
            error = float(np.max(np.abs(residual), initial=0))
            scale = float(np.max(np.abs(rhs[self.free]), initial=0))
            if not np.isfinite(result).all() or error > self.atol+self.rtol*scale:
                raise RuntimeError('Free-motion sparse solve failed its residual gate')
        return result

    def surface_response(self, surface_nodes, impulses_ns):
        """Apply S A_ff^-1 S.T to surface impulses, returning surface delta-v in m/s.

        Node IDs follow the caller's surface ordering. Loads have shape
        [nodes, 3] or [nodes, 3, load_cases]. Prescribed DOFs have zero response.
        Interior DOFs participate in the same volume solve as contact compliance.
        """
        nodes = np.asarray(surface_nodes)
        if (nodes.ndim != 1 or nodes.dtype.kind not in 'iu' or not len(nodes)
                or nodes.min() < 0 or nodes.max() >= len(self.deformable.X)
                or len(np.unique(nodes)) != len(nodes)):
            raise ValueError('Expected distinct mechanical surface node indices')
        loads = np.asarray(impulses_ns, dtype=np.float64)
        if loads.ndim not in (2, 3) or loads.shape[:2] != (len(nodes), 3):
            raise ValueError('Expected surface impulses [nodes, 3] or [nodes, 3, load_cases]')
        dofs = (3*nodes.astype(np.intp)[:, None]+np.arange(3)).ravel()
        rhs = np.zeros((len(self.mass_dofs), *loads.shape[2:]), dtype=np.float64)
        rhs[dofs] = loads.reshape(len(dofs), *loads.shape[2:])
        return self.solve_response(rhs)[dofs].reshape(loads.shape)

    def free_motion(self):
        d, b, h = self.deformable, self.sphere, self.h
        v0 = d.velocity_previous.numpy().reshape(-1)
        load = (self.force0+d.external_force_n+self.nodal_mass[:, None]*self.gravity).numpy().reshape(-1)
        rhs = h*(load-h*(self.K@v0))
        dv = self.solve_response(rhs)
        vsolve = torch.from_numpy((v0+dv).reshape(d.X.shape)).clone()
        vfree = torch.where(d.fixed_mask, torch.zeros_like(vsolve), vsolve)
        linear_error = float(np.max(np.abs((self.A@dv-rhs)[self.free]), initial=0))
        momentum = self.mass_dofs*(vsolve.numpy().ravel()-v0)/h-load+h*(self.K@vsolve.numpy().ravel())
        vb = b.velocity_previous+h*(self.gravity+b.external_force_n/self.mass)
        omega = b.omega_previous+h*b.external_torque_nm/self.inertia
        return FreeMotion(vsolve, vfree, d.q_previous+h*vfree,
            b.center_previous+h*vb, torch.cat((vb, omega)), linear_error,
            float(np.max(np.abs(momentum[self.free]), initial=0)))

    def contact_compliance(self, mapping, *, rhs_chunk=24):
        """W=h*(J_f A_ff^-1 J_f.T + J_b diag(1/m,1/I) J_b.T).

        Includes off-diagonal contact coupling. The full inverse and a dense
        global stiffness are never formed. W itself is dense contact space.
        """
        if isinstance(rhs_chunk, bool) or not isinstance(rhs_chunk, int) or rhs_chunk < 1:
            raise ValueError('Positive integer RHS chunk required')
        d, b = self.deformable, self.sphere
        triangles, weights, basis = (getattr(mapping, k).numpy() for k in ('triangles', 'weights', 'frames'))
        count, ndof = len(triangles), d.X.numel()
        if not count:
            return torch.empty((0, 0), dtype=d.X.dtype)
        # J maps mechanical velocity to sphere-minus-opponent contact velocity.
        row = np.broadcast_to(np.arange(3*count).reshape(count, 3, 1, 1), (count, 3, 3, 3))
        col = np.broadcast_to((3*triangles[:, None, :, None]+np.arange(3)), row.shape)
        val = -basis[:, :, None, :]*weights[:, None, :, None]
        valid = col < ndof
        J = sparse.coo_matrix((val[valid], (row[valid], col[valid])), shape=(3*count, ndof)).tocsr()
        Jf = J[:, self.free]
        W = np.zeros((3*count, 3*count), dtype=np.float64)
        for start in range(0, 3*count, rhs_chunk):
            stop = min(start+rhs_chunk, 3*count)
            rhs = J[start:stop].T.toarray()
            response = self.solve_response(rhs)
            W[:, start:stop] = Jf@response[self.free]
        lever = (mapping.sphere_local_points@b.rotation_previous.T).numpy()
        Jb = np.concatenate((basis, np.cross(lever[:, None, :], basis)), axis=2).reshape(3*count, 6)
        invmass = np.array([1/self.mass]*3+[1/self.inertia]*3)
        W = self.h*(W+(Jb*invmass)@Jb.T)
        if not np.isfinite(W).all():
            raise ValueError('Nonfinite computed contact compliance')
        # Independent sparse RHS solves accumulate slightly different roundoff
        # in reciprocal entries, especially entries whose exact value is zero.
        # Verify reciprocity before storing the mathematically symmetric form.
        asymmetry = float(np.max(np.abs(W-W.T)))
        if asymmetry > 1e-11*float(np.max(np.abs(W))):
            raise RuntimeError('Computed compliance failed reciprocity')
        return torch.from_numpy(.5*(W+W.T))
