"""Combine geometric loads, learned residuals and static axial balance."""
import torch
from pgr.contact import equilibrium as E

FORCE_SCALE = 0.01


def supported_load(geo, residual):
    return geo + torch.where((geo == 0).all(dim=1, keepdim=True), 0., residual)


def r2_loads(geom, center, commands, orientation, output, fingers, rest_com):
    with torch.no_grad():
        old = E.patches_at(geom, center, commands, orientation)
        eligible = bool(center[0] - rest_com[0] > E.LIFT) and all(
            finger.has_initial_patch for finger in geom)
    residual = torch.stack([FORCE_SCALE * (p.weights[:, None] * output[f["obs"][p.nodes]]).sum(0)
                            for p, f in zip(old, fingers)])
    status = "inactive" if all(p.valid for p in old) else "invalid_patch"
    patches, shift = old, center.new_zeros(())
    if eligible:
        rz = residual[:, 2].sum()
        shift, patches, status = E.solve(geom, center, commands, orientation, old, rz)
        if status in ("balanced", "boundary"):
            if torch.is_grad_enabled() and (center.requires_grad or rz.requires_grad or orientation.requires_grad):
                if status == "balanced":
                    shift = E.EquilibriumShift.apply(center, rz, shift, geom, commands, orientation)
                patches = E.patches_at(geom, center + E.z_shift(shift), commands, orientation)
    return old, patches, shift, status, torch.stack([p.geo for p in patches]), residual
