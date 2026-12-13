"""One-shot inference for the released analytic-sphere checkpoints."""
from copy import copy
import torch

from pgr.contact.loads import FORCE_SCALE, supported_load
from pgr.contact.projection import sphere_projection
from pgr.inference.oneshot import FullQueries
from pgr.mechanics.response import finger_shapes
from pgr.contact import sphere_equilibrium as sphere_r2
from pgr.contact.sphere_equilibrium import ContactSurface as SphereSurface


class ReleasedQueries(FullQueries):
    def __init__(self, case, row, norm, tables, mesh):
        super().__init__(case, row, norm, tables, mesh)
        self.initial_height = self.initial.q[self.sphere, 0].mean()
        self.radii = self.raw[:, 18].tolist()
        self.settling_shapes = None
        self.closing_targets = None

    @torch.no_grad()
    def contact_geometry(self, sphere, output, index, rotation):
        center = sphere.mean(0)
        if self.closing_targets is not None:
            target, blend = self.closing_targets[index]
            if blend:
                sphere = sphere + sphere_r2.z_shift((target-center[2])*blend)
                center = sphere.mean(0)
        commands = self.raw[index, 9:15].reshape(2, 3).to(center)
        radius = self.radii[index]
        surfaces = self.surfaces
        time = self.durations[index]
        if self.settling_shapes is not None and time <= 1.000001:
            frame = round(time*100)
            if abs(time-frame*.01) > 1e-6:
                raise ValueError("Settling table requires the 10 ms reference schedule")
            surfaces = [copy(s) for s in self.surfaces]
            for s, history in zip(surfaces, self.settling_shapes):
                s.sag = history[frame]
                s.cached = None
        eligible = bool(center[0] - self.initial_height > sphere_r2.LIFT) and all(
            ((s.sag - (center - c)).norm(dim=1) < radius + sphere_r2.PATCH).any()
            for s, c in zip(surfaces, commands))
        geom = ([s.neighborhood(center - c, radius) for s, c in zip(surfaces, commands)]
                if eligible else surfaces)
        old = sphere_r2.patches_at(geom, center, commands, radius)
        residual = torch.stack([FORCE_SCALE * (p.weights[:, None] * output[f["obs"][p.nodes]]).sum(0)
                                for p, f in zip(old, self.fingers)])
        patches, status, shift = old, "inactive", center.new_zeros(())
        if eligible:
            shift, patches, status = sphere_r2.solve(geom, center, commands, radius, old, residual[:, 2].sum())
            if status in ("balanced", "boundary"):
                sphere = sphere + sphere_r2.z_shift(shift).to(sphere)
        self.last_status, self.last_shift = status, shift
        geo = torch.stack([p.geo for p in patches])
        raw = supported_load(geo, residual) if self.release_residual == "supported" else geo + residual
        self.last_raw_forces = raw
        loads, state = raw, "off"
        if status in ("balanced", "boundary"):
            norms = geo.norm(dim=1, keepdim=True)
            if (norms > 0).all():
                weight = self.raw[index, 19].double() * self.raw[index, 15:18].double()
                loads = sphere_projection(raw, geo / norms, weight).to(raw)
                state = "projected"
            else:
                state = "no_normal"
        self.projection_state = state
        if self.writer is not None:
            values = torch.cat((shift.view(1), residual.norm(dim=1), raw.norm(dim=1),
                                loads.norm(dim=1), (loads - raw).norm(dim=1))).mul(1000).tolist()
            self.writer.writerow([self.phase, self.case_id, index + 1, status, state, *values])
        return sphere, finger_shapes(surfaces, patches, old, loads, commands, self.curvatures, self.row_layout)
