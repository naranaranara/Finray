from copy import copy
from dataclasses import replace
import numpy as np
import torch
from mesh_contact import MeshFinger
import base
import equilibrium as E
from quadratic_response import QuadraticResponse
from pgr.inference_sofa import _apply_sphere_residual, _sphere_residual_prior
from pgr.models.grip import mesh_geometry, spatial_pool_geometry

FORCE_SCALE = 0.01
CUTOFF = 0.2

def supported_load(geo, residual):
    return geo + torch.where((geo == 0).all(dim=1, keepdim=True), 0., residual)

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


def project_loads(raw, arms, weight):
    """Orthogonal load correction, including incompatible external wrenches."""
    left, right = arms.double().unbind()
    load = raw.double()
    eye = torch.eye(3, device=load.device, dtype=load.dtype)
    a = torch.cat((torch.cat((eye, eye), 1), torch.cat((skew(left), skew(right)), 1)))
    zero = torch.zeros_like(a)
    block = torch.cat((torch.cat((zero, a), 1), torch.cat((a.T, zero), 1)))
    residual = torch.cat((weight, weight.new_zeros(3))) - a @ load.flatten()
    return load + (TruncatedInverse.apply(block)[6:, :6] @ residual).view(2, 3)

class EquilibriumShift(torch.autograd.Function):
    """Implicit derivative of the converged scalar R2 balance on its active branch."""

    @staticmethod
    def forward(ctx, center, residual_z, solution, surfaces, commands, rotation):
        ctx.save_for_backward(center, solution, rotation)
        ctx.geometry = surfaces, commands
        return solution

    @staticmethod
    def backward(ctx, upstream):
        center, solution, rotation = ctx.saved_tensors
        surfaces, commands = ctx.geometry
        with torch.enable_grad():
            at_root = (center.detach() + E.z_shift(solution)).detach().requires_grad_()
            orientation = rotation.detach().requires_grad_()
            patches = E.patches_at(surfaces, at_root, commands, orientation)
            balance = patches[0].geo[2] + patches[1].geo[2]
            grads = (torch.autograd.grad(balance, (at_root, orientation), allow_unused=True)
                     if balance.requires_grad else (None, None))
        grad = grads[0] if grads[0] is not None else torch.zeros_like(center)
        scale = torch.where(grad[2].abs() > 1e-8, -upstream / grad[2], 0.)
        return scale * grad, scale, None, None, None, None if grads[1] is None else scale * grads[1]


class FullQueries(base.MatchedQueries):
    def __init__(self, case, row, norm, tables, mesh):
        super().__init__(case, row, norm)
        self.object_mesh = mesh
        g = case.metadata["arrays"].geometry
        self.rest_rotation = mesh.V.new_tensor(g["sphere_initial_rotation"])
        self.rest_com = mesh.V.new_tensor(g["sphere_initial_center_m"])
        self.cloud_offset = self.problem.X[self.sphere].double().mean(0) - self.rest_com
        self.fingers = []
        offsets = []
        for side, table in enumerate(tables):
            ids = (self.problem.body_id == side).nonzero(as_tuple=True)[0]
            self.fingers.append(dict(obs=ids[table["obs_local"]]))
            fixed = self.conditions[0].fixed_mask[ids].all(1)
            delta = self.problem.X[ids][fixed] - table["x_sag"][fixed]
            if not len(delta) or not torch.allclose(delta, delta[:1].expand_as(delta), atol=1e-7, rtol=0):
                raise ValueError("Finger clamps do not match the reference mechanics table by translation")
            offsets.append(delta.mean(0))
        self.finger_offsets = torch.stack(offsets)
        self.sphere_priors = {}
        # Frame-zero inputs and graph topology are fixed for all one-shot queries.
        with torch.no_grad():
            object_mask = self.reference["node"][:, 2] == 1
            object_nodes = object_mask.nonzero(as_tuple=True)[0]
            if object_nodes.numel() < 3:
                raise ValueError("Rigid object requires at least three reference nodes")
            offset, support = spatial_pool_geometry(
                self.node, self.world, self.reference, object_mask, self.node.dtype
            )
            self.reference["fixed_object_pool"] = object_nodes, offset, support
            self.reference["fixed_mesh_inputs"] = mesh_geometry(self.node, self.problem.mesh_edges)
        self.last_forces = None
        self.surfaces = [t["surface"] for t in tables]
        self.curvatures = [t["quadratic"] for t in tables]
        self.sag_fraction = None

    def set_sag_profile(self, profile):
        time = np.asarray(profile["time_s"], dtype=float)
        fraction = np.asarray(profile["fraction"], dtype=float)
        if (time.ndim != 1 or time.size < 2 or time.shape != fraction.shape
                or not np.isfinite(time).all() or not np.isfinite(fraction).all()
                or time[0] != 0 or fraction[0] != 0 or fraction[-1] != 1
                or np.any(np.diff(time) <= 0)):
            raise ValueError("Expected an ordered rest-to-settled sag profile in seconds")
        self.sag_fraction = np.interp(self.durations, time, fraction).tolist()
        self.rest_surfaces = [self.problem.X[f["obs"]] - offset
                              for f, offset in zip(self.fingers, self.finger_offsets)]

    def surfaces_at(self, index):
        if self.sag_fraction is None or self.sag_fraction[index] == 1.:
            return self.surfaces
        surfaces = []
        for settled, rest in zip(self.surfaces, self.rest_surfaces):
            surface = copy(settled)
            surface.sag = torch.lerp(rest, settled.sag, self.sag_fraction[index])
            surfaces.append(surface)
        return surfaces

    def predict(self, model, norm, index):
        context = self.conditioning[index]
        for stage in (model.input_norm, *model.node_norms, *model.force_norms):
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
                prior = _sphere_residual_prior(self.problem, self.initial, self.sphere, dt)
            self.sphere_priors[dt] = prior
        sphere, rotation = _apply_sphere_residual(prior, pose, self.scale, self.initial.q.dtype)
        if self.offset[index]:
            sphere = sphere + sphere.new_tensor([self.offset[index], 0., 0.])
        point = (self.initial.q + condition.dt * self.initial.velocity).clone()
        sphere, responses = self.contact_geometry(
            sphere, output, index, rotation, getattr(model, "contact_energy", None))
        point.index_copy_(0, self.sphere, sphere)
        forces = []
        for finger, (shape, F) in zip(self.fingers, responses):
            point.index_copy_(0, finger["obs"], shape)
            forces.append(F)
        point = torch.where(condition.fixed_mask, self.problem.X + condition.prescribed_u, point)
        self.last_forces = torch.stack(forces)  # force ON each finger [N]; force on sphere = -F
        return replace(self.initial, q=point, object_rotation=rotation,
                       velocity=(point - self.initial.q) / condition.dt)

    def r2_loads(self, geom, center, commands, orientation, output):
        with torch.no_grad():
            old = E.patches_at(geom, center, commands, orientation)
            eligible = bool(center[0] - self.rest_com[0] > E.LIFT) and all(
                finger.has_initial_patch for finger in geom)
        residual = torch.stack([FORCE_SCALE * (p.weights[:, None] * output[f["obs"][p.nodes]]).sum(0)
                                for p, f in zip(old, self.fingers)])
        status = "inactive" if all(p.valid for p in old) else "invalid_patch"
        patches, shift = old, center.new_zeros(())
        if eligible:
            rz = residual[:, 2].sum()
            shift, patches, status = E.solve(geom, center, commands, orientation, old, rz)
            if status in ("balanced", "boundary"):
                if torch.is_grad_enabled() and (center.requires_grad or rz.requires_grad or orientation.requires_grad):
                    if status == "balanced":
                        shift = EquilibriumShift.apply(center, rz, shift, geom, commands, orientation)
                    patches = E.patches_at(geom, center + E.z_shift(shift), commands, orientation)
        return old, patches, shift, status, torch.stack([p.geo for p in patches]), residual

    def contact_geometry(self, sphere, output, index, rotation, energy=None):
        center = sphere.double().mean(0) - rotation @ self.cloud_offset
        commands = self.raw[index, 9:15].reshape(2, 3) + self.finger_offsets
        orientation = rotation @ self.rest_rotation
        closing = torch.zeros_like(commands)
        closing[:, 2] = self.delta[index, :, 2]
        surfaces = self.surfaces_at(index)
        geom = [MeshFinger(surface, self.object_mesh, center - cmd, orientation, stroke)
                for surface, cmd, stroke in zip(surfaces, commands, closing)]
        if energy is None:
            old, patches, shift, status, geo, residual = self.r2_loads(
                geom, center, commands, orientation, output)
        else:
            import contact_energy
            for finger in self.fingers:
                if "energy_edges" not in finger:
                    finger["energy_edges"] = contact_energy.surface_edges(
                        self.problem.faces.cpu().numpy(), finger["obs"], len(self.problem.X))
            old, patches, shift, status, geo, residual = contact_energy.decode(
                energy, self.surface_spec, geom, center, commands, orientation,
                self.fingers, output, FORCE_SCALE, center[0] - self.rest_com[0] > E.LIFT)
        if status in ("balanced", "boundary"):
            sphere = sphere + E.z_shift(shift).to(sphere)
        self.last_status, self.last_shift = status, shift.detach()
        raw = geo + residual
        self.last_raw_forces = raw.detach()
        loads, state = raw, "off"
        # Comparison arm: train with the Z balance only and project at inference.
        training_off = torch.is_grad_enabled() and not getattr(self, "project_in_training", True)
        if status in ("balanced", "boundary") and training_off:
            state = "training_off"
        elif status in ("balanced", "boundary"):
            norms = geo.norm(dim=1, keepdim=True)
            if (norms > 0).all():
                arms = torch.stack([p.arm for p in patches]) / self.object_mesh.bound_radius
                weight = self.raw[index, 19].double() * self.raw[index, 15:18].double()
                loads = project_loads(raw, arms, weight).to(raw)
                state = "projected"
            else:
                state = "no_normal"
        self.projection_state = state
        if getattr(self, "capture_contact_patches", False):
            self.last_contact_patches = patches
        if self.writer is not None:
            values = torch.cat((shift.detach().view(1), residual.detach().norm(dim=1),
                                raw.detach().norm(dim=1), loads.detach().norm(dim=1),
                                (loads.detach() - raw.detach()).norm(dim=1))).mul(1000).tolist()
            self.writer.writerow([self.phase if not torch.is_grad_enabled() else "train",
                                  self.case_id, index + 1, status, state, *values])
        return sphere, self.finger_shapes(surfaces, patches, old, loads, commands)

    def finger_shapes(self, surfaces, patches, old, loads, commands):
        responses = []
        # At inference both displacement terms vanish for an exactly zero load.
        # Training still needs the derivative of the linear response at zero.
        deform = [True] * len(loads) if torch.is_grad_enabled() else loads.ne(0).any(dim=1).tolist()
        for s, curvature, patch, original, total, command, active in zip(
                surfaces, self.curvatures, patches, old, loads, commands, deform):
            support = patch if len(patch.nodes) else original
            shape = s.sag
            if active and len(support.nodes):
                cols = s.dofs(support.nodes)
                if self.row_layout:
                    field = (support.weights.to(total)[:, None] * total).flatten() @ s.response_rows.index_select(0, cols)
                    linear = field.reshape_as(s.sag)
                else:
                    linear = s.displacement(None, cols, support.weights.to(total), total)
                shape = shape + linear + curvature(linear)
            responses.append((shape + command, total))
        return responses

def make_queries(cases, norm, tables, quadratic_dir, row_layout=False, writer=None, phase="check", object_surfaces=None,
                 tables_manifest=None, project_in_training=True, quadratic=True, release_residual=None,
                 settling_table=None, closing_table=None, static_sag=False):
    manifest = base.read(tables_manifest or base.OUT / "tables_manifest.json")
    surface_cls, query_cls = E.ContactSurface, FullQueries
    if release_residual is not None:
        if release_residual not in ("supported", "legacy"):
            raise ValueError(f"Unknown released sphere residual rule: {release_residual}")
        from released_sphere import ReleasedQueries, SphereSurface
        surface_cls, query_cls = SphereSurface, ReleasedQueries
    for side, table in zip(("left", "right"), tables):
        surface = table["surface"] = surface_cls(table)
        if row_layout:
            surface.response_rows = surface.G.T.contiguous()
        # quadratic=False is the linear sag-state ablation: same loads, balance and projection.
        table["quadratic"] = (QuadraticResponse(quadratic_dir / f"{side}.npz", manifest[side]["sha256"], table["G"])
                              if quadratic else torch.zeros_like)
    pi = base.pi_table()
    from mesh_prior import case_surface
    if (settling_table or closing_table) and release_residual is None:
        raise ValueError("Sphere lookup tables require released one-shot inference")
    if static_sag and settling_table:
        raise ValueError("Choose either static sag or a settling table")
    if release_residual == "supported" and not static_sag and settling_table is None:
        settling_table = base.OUT.parent / "checkpoints" / "sphere_settling.npz"
    prior_hashes = {name: base.file_hash(path) for name, path in
                    (("settling", settling_table), ("closing", closing_table)) if path}
    if settling_table:
        from sphere_priors import load_settling
        settling = load_settling(settling_table, tables)
    if closing_table:
        from sphere_priors import closing_targets
        with np.load(closing_table) as a:
            closing = dict(a)
    cache, queries = {}, {}
    for cid, case in cases.items():
        mesh, row, spec = case_surface(cid, case, object_surfaces, cache, pi)
        if release_residual is not None and spec["kind"] != "sphere_mesh":
            raise ValueError(f"Released sphere contact requires a sphere for {cid}")
        queries[cid] = query_cls(case, row, norm, tables, mesh)
        if release_residual is not None:
            queries[cid].release_residual = release_residual
        q = queries[cid]
        if prior_hashes:
            q.prior_hashes = prior_hashes
        if settling_table:
            for f, h in zip(q.fingers, settling):
                if not torch.allclose(h[0], q.problem.X[f["obs"]], rtol=0, atol=1e-7):
                    raise ValueError("Settling table and initial finger mesh differ")
            q.settling_shapes = settling
        if closing_table:
            q.closing_targets = closing_targets(closing, q.radii[0], float(q.rest_com[2]),
                                                float(q.raw[0,19]), q.raw[:,[11,14]].cpu().numpy(), q.durations)
        queries[cid].surface_spec = spec
        queries[cid].pi_row = row
    for cid, q in queries.items():
        q.case_id, q.row_layout, q.writer, q.phase = cid, row_layout, writer, phase
        q.project_in_training = project_in_training
    return queries
