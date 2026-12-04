from dataclasses import replace
import torch
import base
import equilibrium as E
from quadratic_response import QuadraticResponse
from pgr.inference_sofa import _apply_sphere_residual, _sphere_residual_prior
from pgr.models.grip import mesh_geometry, spatial_pool_geometry

PATCH = E.PATCH
FORCE_SCALE = 0.01
CUTOFF = 0.2

def skew(n):
    z = n.new_zeros(())
    return torch.stack((torch.stack((z, -n[2], n[1])), torch.stack((n[2], z, -n[0])),
                        torch.stack((-n[1], n[0], z))))

class TruncatedInverse(torch.autograd.Function):
    """Filtered symmetric inverse with a finite derivative at repeated eigenvalues."""

    @staticmethod
    def forward(ctx, matrix):
        values, basis = torch.linalg.eigh(matrix)
        keep = values.abs() >= CUTOFF * values.abs().amax()
        inv = torch.where(keep, values.reciprocal(), 0.)
        ctx.save_for_backward(values, basis, keep, inv)
        return (basis * inv) @ basis.T

    @staticmethod
    def backward(ctx, upstream):
        values, basis, keep, inv = ctx.saved_tensors
        # Divided differences of the spectral filter, on a fixed cutoff branch.
        mixed = keep[:, None] != keep[None, :]
        gap = torch.where(mixed, values[:, None] - values[None, :], 1.)
        slope = torch.where(mixed, (inv[:, None] - inv[None, :]) / gap, -inv[:, None] * inv[None, :])
        return basis @ (slope * (basis.T @ ((upstream + upstream.T) * .5) @ basis)) @ basis.T


def project_loads(raw, normals, weight):
    """Orthogonal load correction, including incompatible external wrenches."""
    left, right = normals.double().unbind()
    load = raw.double()
    if torch.dot(left, right) > 0:
        # Nearby contacts can drop additional modes under the reference cutoff.
        eye = torch.eye(3, device=load.device, dtype=load.dtype)
        a = torch.cat((torch.cat((eye, eye), 1), torch.cat((skew(left), skew(right)), 1)))
        zero = torch.zeros_like(a)
        block = torch.cat((torch.cat((zero, a), 1), torch.cat((a.T, zero), 1)))
        residual = torch.cat((weight, weight.new_zeros(3))) - a @ load.flatten()
        return load + (TruncatedInverse.apply(block)[6:, :6] @ residual).view(2, 3)
    # Opposing normals retain all five nonzero modes. Remove the unachievable
    # wrench along the left null vector before solving for the load difference.
    chord = left - right
    length = chord.norm()
    axis = chord / length
    moment_arm = .5 * (left + right)
    v = torch.linalg.cross(moment_arm, axis)
    null_component = torch.dot(v, weight) / (1. + torch.dot(v, v))
    resultant = weight - v * null_component
    moment = -axis * null_component
    half_diff = (torch.linalg.cross(axis, torch.linalg.cross(moment_arm, resultant) - moment) / length
                 + .5 * axis * torch.dot(axis, load[0] - load[1]))
    return torch.stack((.5 * resultant + half_diff, .5 * resultant - half_diff))

class EquilibriumShift(torch.autograd.Function):
    """Implicit derivative of the converged scalar R2 balance on its active branch."""

    @staticmethod
    def forward(ctx, center, residual_z, solution, surfaces, commands, radius):
        ctx.save_for_backward(center, solution)
        ctx.geometry = surfaces, commands, radius
        return solution

    @staticmethod
    def backward(ctx, upstream):
        center, solution = ctx.saved_tensors
        surfaces, commands, radius = ctx.geometry
        with torch.enable_grad():
            at_root = (center.detach() + E.z_shift(solution)).detach().requires_grad_()
            patches = E.patches_at(surfaces, at_root, commands, radius)
            balance = patches[0].geo[2] + patches[1].geo[2]
            if balance.requires_grad:
                grad, = torch.autograd.grad(balance, at_root)
            else:
                grad = torch.zeros_like(center)
        # Flat balance has no locally identifiable root. Keep the translation
        # fixed on that branch, as for an inactive correction.
        scale = torch.where(grad[2].abs() > 1e-8, -upstream / grad[2], 0.)
        return scale * grad, scale, None, None, None, None

class FullQueries(base.MatchedQueries):
    def __init__(self, case, row, norm, tables):
        super().__init__(case, row, norm)
        self.fingers = []
        for i, table in enumerate(tables):
            nodes = (self.problem.body_id == i).nonzero(as_tuple=True)[0]
            obs = nodes[table["obs_local"]]
            self.fingers.append(dict(obs=obs, G=table["G"], x_sag=table["x_sag"][table["obs_local"]]))
        self.axes = torch.arange(3, device=self.raw.device)
        self.radii = self.raw[:, 18].tolist()
        self.sphere_priors = {}
        # Frame-zero inputs and graph topology are fixed for all one-shot queries.
        with torch.no_grad():
            object_mask = self.reference["node"][:, 2] == 1
            object_nodes = object_mask.nonzero(as_tuple=True)[0]
            if object_nodes.numel() < 3:
                raise ValueError("Rigid bottle requires at least three reference nodes")
            offset, support = spatial_pool_geometry(
                self.node, self.world, self.reference, object_mask, self.node.dtype
            )
            self.reference["fixed_object_pool"] = object_nodes, offset, support
            self.reference["fixed_mesh_inputs"] = mesh_geometry(self.node, self.problem.mesh_edges)
        self.last_forces = None
        self.surfaces = [t["surface"] for t in tables]
        self.curvatures = [t["quadratic"] for t in tables]
        self.initial_height = self.initial.q[self.sphere, 0].mean()

    def predict(self, model, norm, index):
        context = self.conditioning[index]
        for stage in (model.input_norm, *model.node_norms):
            stage.lift_inputs = context
        condition = replace(self.conditions[index], graph_features=self.raw[index], dt=self.durations[index])
        # Every node sees the same query. Encode it once and let the GNN
        # broadcast the conditioning features across nodes.
        graph = self.graphs[index:index + 1]
        output, pose = model(self.node, self.problem.mesh_edges, graph, self.world, self.reference)
        # Every one-shot query has the same initial state. Only time enters
        # the known rigid motion, so the prior is reusable on later epochs.
        dt = condition.dt
        prior = self.sphere_priors.get(dt)
        if prior is None:
            with torch.no_grad():
                prior = _sphere_residual_prior(self.problem, self.initial, self.sphere, dt, frame_zero=True)
            self.sphere_priors[dt] = prior
        sphere, rotation = _apply_sphere_residual(prior, pose, self.scale, self.initial.q.dtype)
        if self.offset[index]:
            sphere = sphere + sphere.new_tensor([self.offset[index], 0., 0.])
        point = (self.initial.q + condition.dt * self.initial.velocity).clone()
        sphere, responses = self.contact_geometry(sphere, output, index)
        point.index_copy_(0, self.sphere, sphere)
        forces = []
        for finger, (shape, F) in zip(self.fingers, responses):
            point.index_copy_(0, finger["obs"], shape)
            forces.append(F)
        point = torch.where(condition.fixed_mask, self.problem.X + condition.prescribed_u, point)
        self.last_forces = torch.stack(forces)  # force ON each finger [N]; force on sphere = -F
        return replace(self.initial, q=point, object_rotation=rotation,
                       velocity=(point - self.initial.q) / condition.dt)

    def contact_geometry(self, sphere, output, index):
        center = sphere.mean(0)
        commands = self.raw[index, 9:15].reshape(2, 3).to(center)
        radius = self.radii[index]
        with torch.no_grad():
            eligible = bool(center[0] - self.initial_height > E.LIFT) and all(
                ((s.sag - (center - c)).norm(dim=1) < radius + PATCH).any()
                for s, c in zip(self.surfaces, commands))
            geom = ([s.neighborhood(center - c, radius) for s, c in zip(self.surfaces, commands)]
                    if eligible else self.surfaces)
            old = E.patches_at(geom, center, commands, radius)
        residual = torch.stack([FORCE_SCALE * (p.weights[:, None] * output[f["obs"][p.nodes]]).sum(0)
                                for p, f in zip(old, self.fingers)])
        patches, status, shift = old, "inactive", center.new_zeros(())
        if eligible:
            rz = residual[:, 2].sum()
            shift, patches, status = E.solve(geom, center, commands, radius, old, rz)
            if status in ("balanced", "boundary"):
                if torch.is_grad_enabled() and (center.requires_grad or rz.requires_grad):
                    if status == "balanced":
                        shift = EquilibriumShift.apply(center, rz, shift, geom, commands, radius)
                    patches = E.patches_at(geom, center + E.z_shift(shift), commands, radius)
                sphere = sphere + E.z_shift(shift)
        self.last_status, self.last_shift = status, shift.detach()
        geo = torch.stack([p.geo for p in patches])
        raw = geo + residual
        loads, state = raw, "off"
        if status in ("balanced", "boundary"):
            norms = geo.norm(dim=1, keepdim=True)
            if (norms > 0).all():
                normals = geo / norms
                weight = self.raw[index, 19].double() * self.raw[index, 15:18].double()
                loads = project_loads(raw, normals, weight).to(raw)
                state = "projected"
            else:
                state = "no_normal"
        self.projection_state = state
        if self.writer is not None:
            values = torch.cat((shift.detach().view(1), residual.detach().norm(dim=1),
                                raw.detach().norm(dim=1), loads.detach().norm(dim=1),
                                (loads.detach() - raw.detach()).norm(dim=1))).mul(1000).tolist()
            self.writer.writerow([self.phase if not torch.is_grad_enabled() else "train",
                                  self.case_id, index + 1, status, state, *values])
        responses = []
        for s, curvature, patch, original, total, command in zip(
                self.surfaces, self.curvatures, patches, old, loads, commands):
            support = patch if len(patch.nodes) else original
            shape = s.sag
            if len(support.nodes):
                cols = s.dofs(support.nodes)
                if self.row_layout:
                    field = (support.weights[:, None] * total).flatten() @ s.response_rows.index_select(0, cols)
                    linear = field.reshape_as(s.sag)
                else:
                    linear = s.displacement(None, cols, support.weights, total)
                shape = shape + linear + curvature(linear)
            responses.append((shape + command, total))
        return sphere, responses

def make_queries(cases, norm, tables, quadratic_dir, row_layout=False, writer=None, phase="check"):
    manifest = base.read(base.OUT / "tables_manifest.json")
    for side, table in zip(("left", "right"), tables):
        surface = table["surface"] = E.ContactSurface(table)
        if row_layout:
            surface.response_rows = surface.G.T.contiguous()
        table["quadratic"] = QuadraticResponse(quadratic_dir / f"{side}.npz",
                                                 manifest[side]["sha256"], table["G"])
    pi = base.pi_table()
    queries = {cid: FullQueries(case, pi[cid], norm, tables) for cid, case in cases.items()}
    for cid, q in queries.items():
        q.case_id, q.row_layout, q.writer, q.phase = cid, row_layout, writer, phase
    return queries
