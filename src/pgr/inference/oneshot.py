"""Predict rigid pose, contact loads and deformed finger surfaces for one query."""
from copy import copy
from dataclasses import replace

import numpy as np
import torch

from pgr.contact import equilibrium as E
from pgr.contact.loads import r2_loads, supported_load
from pgr.contact.mesh import MeshFinger
from pgr.contact.projection import project_loads
from pgr.inference.pose import _apply_sphere_residual, _sphere_residual_prior
from pgr.inference.queries import MatchedQueries
from pgr.mechanics.response import finger_shapes
from pgr.models.grip import mesh_geometry, spatial_pool_geometry


class FullQueries(MatchedQueries):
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
        self.settling_shapes = None
        self.cup_supported = False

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
        if self.cup_supported:
            self.last_residual = residual.detach()
            raw = supported_load(geo, residual)
        else:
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
        return sphere, finger_shapes(surfaces, patches, old, loads, commands, self.curvatures, self.row_layout)
