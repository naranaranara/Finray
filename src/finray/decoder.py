"""Encode one independent query and decode the learned rigid pose and loads."""
from copy import copy
from dataclasses import replace

import torch

from finray.contact import equilibrium as E, sphere as sphere_r2
from finray.contact.equilibrium import FORCE_SCALE, r2_loads, supported_load
from finray.contact.mesh import MeshFinger
from finray.contact.projection import project_loads, sphere_projection
from finray.data.contracts import rotation_from_vector, validate_rotation
from finray.data.priors import case_surface, load_settling
from finray.data.protocol import CONFIG_DIR, ROOT, SPHERE_CONFIG, pi_table, read
from finray.data.sofa import file_hash, inputs
from finray.geometry import build_contact_edges
from finray.mechanics import QuadraticResponse, finger_shapes
from finray.model import mesh_geometry, spatial_pool_geometry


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


class MatchedQueries:
    """Prepare the shared graph and the time-dependent controls once per case."""

    def __init__(self, case, row, norm):
        problem, initial, conditions = case.problem, case.initial, case.conditions
        self.problem = problem
        self.initial = initial.detached()
        self.conditions = conditions
        origin = conditions[0].graph_features
        self.origin_time = float(origin[0])
        if self.origin_time != 0.:
            raise ValueError("Direct queries require the recorded zero origin")
        self.origin_command = origin[3:9].clone()

        self.sphere = (self.problem.body_id == 2).nonzero(as_tuple=True)[0]
        self.world = build_contact_edges(
            self.initial.q, self.problem.body_id, self.problem.world_radius, max_neighbors=32
        )
        self.node, _, self.reference, _, self.scale = inputs(
            self.problem, self.initial, conditions[0], norm
        )
        raw = torch.stack([c.graph_features for c in self.conditions])
        raw[:, 0] = self.origin_time
        raw[:, 2] = raw[:, 1] - raw[:, 0]
        raw[:, 3:9] = self.origin_command
        self.durations = raw[:, 2].cpu().tolist()
        self.raw = raw
        self.graphs = (raw - norm.values[4]) / norm.values[5]
        self.delta = raw[:, 9:15].reshape(-1, 2, 3) - self.origin_command.reshape(2, 3)
        commands = raw[:, (9, 12)].double().mean(1) - self.origin_command[[0, 3]].double().mean()
        pi, gate = row["pi"], row["gate"]
        self.conditioning = torch.stack((
            torch.full_like(commands, pi / (1 + pi)),
            torch.full_like(commands, gate),
            commands / 0.02,
        ), dim=1).to(self.node)
        self.offset = commands.cpu().tolist() if gate else [0.] * len(self.conditions)


class GraspQueries(MatchedQueries):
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
        self.settling_shapes = None
        self.inference = False

    def surfaces_at(self, index):
        if self.settling_shapes is not None and self.durations[index] <= 1.000001:
            t = self.durations[index]
            frame = round(t * 100)
            if abs(t - frame * .01) > 1e-6:
                raise ValueError("Settling table requires the 10 ms reference schedule")
            surfaces = [copy(surface) for surface in self.surfaces]
            for surface, history in zip(surfaces, self.settling_shapes):
                surface.sag = history[frame]
                surface.cached = None
            return surfaces
        return self.surfaces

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
                prior = _sphere_residual_prior(self.problem, self.initial, self.sphere, dt)
            self.sphere_priors[dt] = prior
        sphere, rotation = _apply_sphere_residual(prior, pose, self.scale, self.initial.q.dtype)
        if self.offset[index]:
            sphere = sphere + sphere.new_tensor([self.offset[index], 0., 0.])
        point = (self.initial.q + condition.dt * self.initial.velocity).clone()
        sphere, responses = self.contact_geometry(
            sphere, output, index, rotation)
        point.index_copy_(0, self.sphere, sphere)
        forces = []
        for finger, (shape, F) in zip(self.fingers, responses):
            point.index_copy_(0, finger["obs"], shape)
            forces.append(F)
        point = torch.where(condition.fixed_mask, self.problem.X + condition.prescribed_u, point)
        self.last_forces = torch.stack(forces)  # force ON each finger [N]; force on sphere = -F
        return replace(self.initial, q=point, object_rotation=rotation,
                       velocity=(point - self.initial.q) / condition.dt)

    def finish(self, index, surfaces, patches, old, commands, geo, residual):
        # Training uses the original additive PGR decoder. At replay the
        # residual may only act on a finger with geometric support.
        raw = supported_load(geo, residual) if self.inference else geo + residual
        loads, state = raw, "off"
        if self.last_status in ("balanced", "boundary"):
            norms = geo.norm(dim=1, keepdim=True)
            if (norms > 0).all():
                weight = self.raw[index, 19].double() * self.raw[index, 15:18].double()
                if self.analytic_sphere:
                    loads = sphere_projection(raw, geo / norms, weight).to(raw)
                else:
                    arms = torch.stack([p.arm for p in patches]) / self.object_mesh.bound_radius
                    loads = project_loads(raw, arms, weight).to(raw)
                state = "projected"
            else:
                state = "no_normal"
        self.projection_state = state
        return finger_shapes(surfaces, patches, old, loads, commands, self.curvatures)


class CupQueries(GraspQueries):
    analytic_sphere = False

    def contact_geometry(self, sphere, output, index, rotation):
        center = sphere.double().mean(0) - rotation @ self.cloud_offset
        commands = self.raw[index, 9:15].reshape(2, 3) + self.finger_offsets
        orientation = rotation @ self.rest_rotation
        closing = torch.zeros_like(commands)
        closing[:, 2] = self.delta[index, :, 2]
        surfaces = self.surfaces_at(index)
        geom = [MeshFinger(surface, self.object_mesh, center - cmd, orientation, stroke)
                for surface, cmd, stroke in zip(surfaces, commands, closing)]
        old, patches, shift, status, geo, residual = r2_loads(
            geom, center, commands, orientation, output, self.fingers, self.rest_com)
        if status in ("balanced", "boundary"):
            sphere = sphere + E.z_shift(shift).to(sphere)
        self.last_status, self.last_shift = status, shift.detach()
        self.last_residual = residual.detach()
        return sphere, self.finish(index, surfaces, patches, old, commands, geo, residual)


class SphereQueries(GraspQueries):
    analytic_sphere = True

    def __init__(self, case, row, norm, tables, mesh):
        super().__init__(case, row, norm, tables, mesh)
        self.initial_height = self.initial.q[self.sphere, 0].mean()
        self.radii = self.raw[:, 18].tolist()

    def contact_geometry(self, sphere, output, index, rotation):
        surfaces = self.surfaces_at(index)
        center = sphere.mean(0)
        commands = self.raw[index, 9:15].reshape(2, 3).to(center)
        radius = self.radii[index]
        with torch.no_grad():
            eligible = bool(center[0] - self.initial_height > E.LIFT) and all(
                ((s.sag - (center - c)).norm(dim=1) < radius + sphere_r2.PATCH).any()
                for s, c in zip(surfaces, commands))
            geom = ([s.neighborhood(center - c, radius) for s, c in zip(surfaces, commands)]
                    if eligible else surfaces)
            old = sphere_r2.patches_at(geom, center, commands, radius)
        residual = torch.stack([FORCE_SCALE * (p.weights[:, None] * output[f["obs"][p.nodes]]).sum(0)
                                for p, f in zip(old, self.fingers)])
        patches, status, shift = old, "inactive", center.new_zeros(())
        if eligible:
            rz = residual[:, 2].sum()
            shift, patches, status = sphere_r2.solve(geom, center, commands, radius, old, rz)
            if status in ("balanced", "boundary"):
                if torch.is_grad_enabled() and (center.requires_grad or rz.requires_grad):
                    if status == "balanced":
                        shift = sphere_r2.EquilibriumShift.apply(center, rz, shift, geom, commands, radius)
                    patches = sphere_r2.patches_at(geom, center + sphere_r2.z_shift(shift), commands, radius)
                sphere = sphere + sphere_r2.z_shift(shift)
        self.last_status, self.last_shift = status, shift.detach()
        geo = torch.stack([p.geo for p in patches])
        return sphere, self.finish(index, surfaces, patches, old, commands, geo, residual)


def make_queries(cases, norm, tables, quadratic_dir, *, cup, inference):
    """The training and replay paths share a contact geometry for each object."""
    manifest = read(CONFIG_DIR / "tables_manifest.json")
    surface_cls = E.ContactSurface if cup else sphere_r2.ContactSurface
    query_cls = CupQueries if cup else SphereQueries
    for side, table in zip(("left", "right"), tables):
        table["surface"] = surface_cls(table)
        table["quadratic"] = QuadraticResponse(
            quadratic_dir / f"{side}.npz", manifest[side]["sha256"], table["G"])
    if inference:
        release = read(SPHERE_CONFIG / "release.json")
        path = ROOT / release["settling_table"]
        digest = file_hash(path)
        if digest != release["settling_sha256"]:
            raise ValueError("Bundled settling table differs from the published SHA-256")
        settling = load_settling(path, tables)

    pi, cache, queries = pi_table(), {}, {}
    for cid, case in cases.items():
        mesh, row, spec = case_surface(cid, case, cache, pi)
        if spec["kind"] != ("cup" if cup else "sphere_mesh"):
            raise ValueError(f"Unexpected object geometry for {cid}")
        q = query_cls(case, row, norm, tables, mesh)
        q.inference = inference
        q.surface_spec, q.pi_row = spec, row
        if inference:
            for j, (finger, history) in enumerate(zip(q.fingers, settling)):
                reference = q.problem.X[finger["obs"]]
                if cup:
                    reference = reference - q.finger_offsets[j]
                if not torch.allclose(history[0], reference, rtol=0, atol=1e-7):
                    raise ValueError("Settling table and initial finger mesh differ")
            q.settling_shapes = settling
            q.prior_hashes = {"settling": digest}
        queries[cid] = q
    return queries
