"""Analytic sphere R2 used by the published checkpoints (188e559)."""

from dataclasses import dataclass

import torch

from finray.contact.equilibrium import BRACKET, FORCE_TOL, PATCH, UPDATES, z_shift


@dataclass
class Patch:
    nodes: torch.Tensor
    weights: torch.Tensor
    geo: torch.Tensor
    stiffness_z: torch.Tensor


def r2_magnitude(start, response, radius, supported):
    a = response.square().sum(1)
    b = (start * response).sum(1)
    c = start.square().sum(1) - radius ** 2
    active = (c < 0) & (a > 0) & supported
    disc = torch.where(active, b.square() - a * c, 1.)
    roots = torch.where(active, (disc.sqrt() - b) / torch.where(active, a, 1.), 0.)
    magnitude, limit = roots.max(0)
    return magnitude, limit, active


def z_stiffness(start, response, normal, magnitude, limit, active):
    # Differentiate |x + lambda U - center| = R at the limiting node with
    # patch and normal fixed. Each Newton step then updates both.
    radial = start[limit] + magnitude * response[limit]
    denom = radial.dot(response[limit])
    moving = active[limit] & (denom.abs() > 1e-15)
    return torch.where(moving, normal[2] * radial[2] / torch.where(moving, denom, 1.), 0.)


class ContactSurface:
    def __init__(self, table):
        self.sag = table["x_sag"].index_select(0, table["obs_local"])
        self.G = table["G"]
        self.axes = torch.arange(3, device=self.G.device)
        # For any unit normal and normalized nonnegative patch weights this
        # bounds |u_node| per N, including off-diagonal compliance entries.
        upper = torch.maximum(self.G.amax(1), -self.G.amin(1))
        self.bound = (3 ** 0.5) * upper.reshape(-1, 3).norm(dim=1)
        self.cached = None

    def dofs(self, nodes):
        return (3 * nodes[:, None] + self.axes).flatten()

    def displacement(self, rows, cols, weights, force):
        if rows is None:
            sub = self.G.index_select(1, cols)
        else:
            sub = self.G[self.dofs(rows)[:, None], cols]
        return (sub @ (weights[:, None] * force).flatten()).reshape(-1, 3)

    def patch(self, center, radius):
        ds = self.sag - center
        sag_dist = ds.norm(dim=1)
        nodes = ((1 - (sag_dist - radius).clamp_min(0) / PATCH) > 0).nonzero().flatten()
        relative = ds[nodes]
        for step in range(UPDATES + 1):
            if len(nodes) == 0:
                return Patch(nodes, sag_dist[:0], center.new_zeros(3), center.new_zeros(()))
            dist = relative.norm(dim=1)
            w = (1 - (dist - radius).clamp_min(0) / PATCH).clamp(0, 1)
            weights = w / w.sum()
            start = ds[nodes]
            # With no penetrating node, every R2 update has zero magnitude.
            # Keep the patch weights: the legacy residual still uses them.
            if step == 0 and not torch.is_grad_enabled() and not (start.square().sum(1) < radius ** 2).any():
                return Patch(nodes, weights, center.new_zeros(3), center.new_zeros(()))
            normal = (relative * (weights / dist)[:, None]).sum(0)
            normal = normal / normal.norm()
            cols = self.dofs(nodes)
            response = self.displacement(nodes, cols, weights, normal)
            magnitude, limit, active = r2_magnitude(start, response, radius, True)
            if step == UPDATES:
                stiffness = z_stiffness(start, response, normal, magnitude, limit, active)
                return Patch(nodes, weights, magnitude * normal, stiffness)
            # An excluded node cannot enter the next patch by the triangle
            # inequality. Include roundoff slack, then apply the exact cutoff.
            near = (sag_dist <= radius + PATCH + self.bound * magnitude.detach() + 1e-7).nonzero().flatten()
            relative = ds[near] + magnitude * self.displacement(near, cols, weights, normal)
            keep = (1 - (relative.norm(dim=1) - radius).clamp_min(0) / PATCH) > 0
            nodes, relative = near[keep], relative[keep]

    @torch.no_grad()
    def neighborhood(self, center, radius):
        cached = self.cached
        if cached is None or cached.radius != radius or (cached.anchor - center).norm() > Neighborhood.REUSE:
            self.cached = Neighborhood(self, center, radius)
        return self.cached


class Neighborhood:
    """Reuse a small compliance block across bracket endpoints and Newton steps.

    Every proposed load is checked on omitted nodes that could reach the
    patch. A changed support or exceeded load bound takes the full search.
    """

    REUSE = 0.5e-3
    LOAD_BOUND = 0.060  # N, a fast-path bound only

    def __init__(self, surface, anchor, radius):
        self.surface, self.anchor, self.radius = surface, anchor.detach().clone(), radius
        gap = (surface.sag - anchor).norm(dim=1) - radius
        margin = PATCH + BRACKET + self.REUSE + 1e-7
        core = gap <= margin + 1e-3
        self.nodes = core.nonzero().flatten()
        outer = (~core) & (gap <= margin + surface.bound * self.LOAD_BOUND)
        outside = outer.nonzero().flatten()
        self.sag = surface.sag[self.nodes]
        self.outside = surface.sag[outside]
        cols = surface.dofs(self.nodes)
        self.G = surface.G[cols[:, None], cols]
        self.check_G = surface.G[surface.dofs(outside)[:, None], cols]

    def patch(self, center, radius):
        ds = self.sag - center
        relative = ds
        loads, magnitudes = [], []
        live = center.new_ones((), dtype=torch.bool)
        for step in range(UPDATES + 1):
            dist = relative.norm(dim=1)
            w = live * (1 - (dist - radius).clamp_min(0) / PATCH).clamp(0, 1)
            live = w.sum() > 0
            weights = w / w.sum().clamp_min(1e-30)
            normal = ((weights / dist.clamp_min(1e-20))[:, None] * relative).sum(0)
            normal = normal / normal.norm().clamp_min(1e-20)
            load = (weights[:, None] * normal).flatten()
            response = (self.G @ load).reshape(-1, 3)
            magnitude, limit, active = r2_magnitude(ds, response, radius, w > 0)
            if step < UPDATES:
                relative = ds + magnitude * response
                loads.append((magnitude * load).detach())
                magnitudes.append(magnitude.detach())
        with torch.no_grad():
            move = (self.check_G @ torch.stack(loads, dim=1)).reshape(len(self.outside), 3, UPDATES)
            outside_dist = ((self.outside - center)[:, :, None] + move).norm(dim=1)
            missed = (outside_dist <= radius + PATCH + 1e-7).any()
            unsafe = (torch.stack(magnitudes) > self.LOAD_BOUND).any() | missed
        if unsafe:
            return self.surface.patch(center, radius)
        stiffness = z_stiffness(ds, response, normal, magnitude, limit, active)
        indices = (w > 0).nonzero().flatten()
        return Patch(self.nodes[indices], weights[indices], magnitude * normal, stiffness)


def patches_at(surfaces, center, commands, radius):
    return [s.patch(center - command, radius) for s, command in zip(surfaces, commands)]


@torch.no_grad()
def solve(surfaces, center, commands, radius, original, residual_z):
    def evaluate(z):
        patches = patches_at(surfaces, center + z_shift(z), commands, radius)
        return patches, patches[0].geo[2] + patches[1].geo[2] + residual_z

    z = center.new_zeros(())
    initial_value = original[0].geo[2] + original[1].geo[2] + residual_z
    if initial_value == 0:
        return z, original, "balanced"
    lo, hi = z - BRACKET, z + BRACKET
    low, flo = evaluate(lo)
    high, fhi = evaluate(hi)
    if flo * fhi > 0:
        return z, original, "no_bracket"
    if flo == 0:
        return lo, low, "boundary"
    if fhi == 0:
        return hi, high, "boundary"
    patches = original
    value = initial_value
    for _ in range(30):
        if value.abs() <= FORCE_TOL:
            return z, patches, "balanced"
        if flo * value > 0:
            lo, flo = z, value
        else:
            hi = z
        slope = patches[0].stiffness_z + patches[1].stiffness_z
        proposal = z - value / slope
        z = torch.where((proposal > lo) & (proposal < hi), proposal, (lo + hi) / 2)
        patches, value = evaluate(z)
    if value.abs() <= FORCE_TOL:
        return z, patches, "balanced"
    return center.new_zeros(()), original, "unconverged"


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
            at_root = (center.detach() + z_shift(solution)).detach().requires_grad_()
            patches = patches_at(surfaces, at_root, commands, radius)
            balance = patches[0].geo[2] + patches[1].geo[2]
            if balance.requires_grad:
                grad, = torch.autograd.grad(balance, at_root)
            else:
                grad = torch.zeros_like(center)
        # Flat balance has no locally identifiable root. Keep the translation
        # fixed on that branch, as for an inactive correction.
        scale = torch.where(grad[2].abs() > 1e-8, -upstream / grad[2], 0.)
        return scale * grad, scale, None, None, None, None
