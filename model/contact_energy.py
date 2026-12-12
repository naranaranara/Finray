"""Optional, differentiable Fin Ray contact decoder. SI outside, mm/mN in the axial law."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus

import equilibrium as E


class SurfaceEnergy(nn.Module):
    """Same weights, features and response parameterization as the surface encoder pilot."""

    def __init__(self, kind, graph=True):
        super().__init__()
        if kind not in ("sphere", "cup"):
            raise ValueError(f"Unsupported contact energy geometry: {kind}")
        self.kind = kind
        self.graph = graph
        self.input = nn.Sequential(nn.Linear(11, 24), nn.SiLU())
        self.message = nn.Sequential(nn.Linear(48, 24), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 4))

    def forward(self, x, adjacency):
        h = self.input(x)
        difference = adjacency @ h - h if self.graph else torch.zeros_like(h)
        h = h + self.message(torch.cat((h, difference), dim=-1))
        near = torch.softmax(-12 * x[:, 3], dim=0) @ h
        v = self.head(torch.cat((h.mean(0), near))).double()
        if self.kind == "cup":
            return torch.stack((20 * softplus(v[0] + 1.1), 3 * v[1].tanh(),
                                .165 * (v[2] + .42).tanh(), 170 * softplus(v[3] + .8)))
        return torch.stack((.012 * v[0].tanh(), 30 + 5 * v[1].tanh(),
                            30 + 5 * v[2].tanh(), .08 + 1.12 * v[3].sigmoid()))


def attach(model, kind, mode, weights=None):
    if mode not in ("graph", "points") or hasattr(model, "contact_energy"):
        raise ValueError("Expected a fresh model and a graph or points energy encoder")
    encoder = SurfaceEnergy(kind, mode == "graph")
    if weights is not None:
        # Legacy pilot files contain both branches but no geometry metadata.
        other = "sphere" if kind == "cup" else "cup"
        if weights.name.startswith(other + "_"):
            raise ValueError(f"Cannot initialize {kind} energy with {other} pilot weights")
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        if payload.get("geometry", kind) != kind:
            raise ValueError("Energy weights and requested object geometry do not match")
        encoder.load_state_dict(payload[mode])
    model.contact_energy = encoder.to(next(model.parameters()).device)
    model.model_config.update(contact_energy=mode, energy_geometry=kind)


def surface_edges(faces, observed, size):
    """Restrict the fixed triangular surface edges to the compliance-table order."""
    local = np.full(size, -1, dtype=np.int64)
    local[observed.detach().cpu().numpy()] = np.arange(len(observed))
    tri = local[faces]
    ij = np.stack((tri.ravel(), np.roll(tri, -1, axis=1).ravel()), axis=1)
    ij = ij[(ij >= 0).all(axis=1)]
    edges = np.unique(np.concatenate((ij, ij[:, ::-1])), axis=0)
    return torch.as_tensor(edges.T.copy(), device=observed.device)


def indentation(kind, spec, surface, relative, rotation, side):
    """Pilot scalar indentation at unloaded sag. The graph uses the actual mesh query."""
    x = relative * 1000
    if kind == "sphere":
        rho = (surface.bound_radius * 1000).square() - x[:, :2].square().sum(1)
        # Exclude points outside the axial silhouette before taking the square root.
        return (rho.clamp_min(1e-20).sqrt() - side * x[:, 2]).masked_fill(rho < 0, -1e4).amax()
    local = x @ rotation
    h = local[:, 0] + 1000 * spec["com_above_base_m"]
    axial = torch.minimum(h, 1000 * spec["height_m"] - h)
    radial = spec["outer_diameter_m"] * 500 - local[:, 1:].norm(dim=1)
    return torch.minimum(axial, radial).amax()


def branches(kind, d, coefficients):
    """Two affine branches of dE/dh for signed compression h in mm."""
    a, b, u, l = coefficients.unbind(-1)
    if kind == "cup":
        return torch.stack((a, a + l), -1), torch.stack((a*d + b, a*d + b - l*u), -1)
    return torch.stack((b, u), -1), torch.stack((b*(d-a), u*(d-a) + (b-u)*l), -1)


def axial_force(kind, law, h):
    slope, intercept = law
    values = slope * h[..., None] + intercept
    if kind == "cup":
        return values.amax(-1).clamp_min(0)
    # Sphere slopes need not be ordered. The change of slope occurs at the knee.
    return torch.where(slope[..., 0] <= slope[..., 1],
                       values.amax(-1), values.amin(-1)).clamp_min(0)


def balance(kind, law, residual):
    """Solve the four bilateral active pairs. Gradients flow through the selected root.

    Left compression changes by -z, right by +z. The external residual is in mN.
    Never certify a root with a separated finger, an extrapolated branch or a flat gap.
    """
    k, b = law
    roots = ((b[0, :, None] - b[1] - residual) /
             (k[0, :, None] + k[1]).clamp_min(1e-12)).flatten()
    magnitudes = axial_force(kind, law, torch.stack((-roots, roots), -1))
    defect = magnitudes[:, 1] - magnitudes[:, 0] + residual
    valid = ((roots.abs() <= 1000 * E.BRACKET) & (magnitudes > 0).all(-1)
             & (defect.abs() <= 1e-8))
    if not valid.any():
        return residual.new_zeros(()), "no_bracket"
    i = defect.abs().masked_fill(~valid, torch.inf).argmin()
    z = roots[i]
    return z, "boundary" if z.abs() >= 1000 * E.BRACKET else "balanced"


@dataclass
class Support:
    nodes: torch.Tensor
    weights: torch.Tensor
    normal: torch.Tensor
    arm: torch.Tensor


def support(finger, center, rotation, side, encoder=None, edges=None):
    """Use the approached face of a thin wall. No compliance or R2 calls here."""
    nodes = finger.core
    xyz = finger.finger.sag[nodes].double()
    relative = xyz - center
    if not len(nodes):
        return Support(nodes, xyz.new_empty(0), center.new_zeros(3), center.new_zeros(3)), None
    gap, normal, cp, _ = finger.mesh.contact_query(relative, rotation, finger.closing, E.PATCH)
    keep = gap < E.PATCH
    nodes, gap, normal, cp = nodes[keep], gap[keep], normal[keep], cp[keep]
    if not len(nodes):
        return Support(nodes, gap, center.new_zeros(3), center.new_zeros(3)), None
    w = 1 - gap.clamp_min(0) / E.PATCH
    w = w / w.sum()
    n = w @ normal
    patch = Support(nodes, w, n / n.norm().clamp_min(1e-20), w @ cp)
    if encoder is None:
        return patch, None
    sign = xyz.new_tensor([1., 1., side])
    features = torch.cat((xyz[keep]*sign*50, gap[:, None]*1000, normal*sign,
                          (cp-relative[keep])*sign*1000, torch.full_like(gap[:, None], side)), 1)
    adjacency = None
    if encoder.graph:
        index = nodes.new_full((len(finger.finger.sag),), -1)
        index[nodes] = torch.arange(len(nodes), device=nodes.device)
        i, j = index[edges].unbind()
        select = (i >= 0) & (j >= 0)
        adjacency = features.new_zeros((len(nodes), len(nodes)), dtype=torch.float32)
        adjacency[i[select], j[select]] = 1
        adjacency = adjacency / adjacency.sum(1, keepdim=True).clamp_min(1)
    return patch, encoder(features.float(), adjacency)


def decode(encoder, spec, geom, center, commands, rotation, fingers, output, scale, lifted):
    """Predict geometric loads once, balance in the learned law and refresh support only."""
    kind = "cup" if spec["kind"] == "cup" else "sphere"
    if spec["kind"] not in ("cup", "sphere", "sphere_mesh") or kind != encoder.kind:
        raise ValueError("Energy checkpoint and object geometry do not match")
    sides = (-1, 1)
    old, coeff, depths = [], [], []
    for s, side, cmd, finger in zip(geom, sides, commands, fingers):
        loc = center - cmd
        p, v = support(s, loc, rotation, side, encoder, finger["energy_edges"])
        old.append(p)
        coeff.append(v if v is not None else center.new_ones(4))
        depths.append(indentation(kind, spec, s.mesh, s.finger.sag.double()-loc, rotation, side))
    residual = torch.stack([scale * (p.weights.to(output)[:, None] *
                            output[f["obs"][p.nodes]]).sum(0) for p, f in zip(old, fingers)])
    law = branches(kind, torch.stack(depths), torch.stack(coeff))
    z, patches, status = center.new_zeros(()), old, "inactive"
    if lifted and all(len(p.nodes) for p in old):
        z, status = balance(kind, law, residual[:, 2].double().sum() * 1000)
        if status in ("balanced", "boundary"):
            shifted = center + E.z_shift(z / 1000)
            patches = [support(s, shifted-cmd, rotation, side)[0]
                       for s, cmd, side in zip(geom, commands, sides)]
            if any(not len(p.nodes) or side*p.normal[2] <= 1e-6 for p, side in zip(patches, sides)):
                z, patches, status = center.new_zeros(()), old, "invalid_patch"
    loads = axial_force(kind, law, torch.stack((-z, z))) / 1000
    geo = []
    for side, p, load in zip(sides, patches, loads):
        if not len(p.nodes):
            geo.append(center.new_zeros(3))
        elif side * p.normal[2] <= 1e-6:
            status = "invalid_patch"
            geo.append(center.new_zeros(3))
        else:
            geo.append(p.normal * (load / p.normal[2].abs()))
    return old, patches, z / 1000, status, torch.stack(geo).to(output), residual
