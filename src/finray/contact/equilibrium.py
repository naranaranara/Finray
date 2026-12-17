"""Self-consistent R2 contact and a bounded closing-axis equilibrium solve."""

from dataclasses import dataclass

import torch

PATCH = 1e-3
UPDATES = 3

BRACKET = 1e-3
LIFT = 10e-3
FORCE_TOL = 1e-7  # N


@dataclass
class Patch:
    nodes: torch.Tensor
    weights: torch.Tensor
    geo: torch.Tensor
    stiffness_z: torch.Tensor
    arm: torch.Tensor | None = None
    valid: bool = True


class ContactSurface:
    def __init__(self, table):
        self.sag = table["x_sag"].index_select(0, table["obs_local"])
        self.G = table["G"]
        self.axes = torch.arange(3, device=self.G.device)
        # For any unit normal and normalized nonnegative patch weights this
        # bounds |u_node| per N, including off-diagonal compliance entries.
        upper = torch.maximum(self.G.amax(1), -self.G.amin(1))
        self.bound = (3 ** 0.5) * upper.reshape(-1, 3).norm(dim=1)

    def dofs(self, nodes):
        return (3 * nodes[:, None] + self.axes).flatten()

    def displacement(self, rows, cols, weights, force):
        if rows is None:
            sub = self.G.index_select(1, cols)
        else:
            sub = self.G[self.dofs(rows)[:, None], cols]
        load = (weights[:, None] * force).flatten()
        return (sub.to(load.dtype) @ load).reshape(-1, 3)

def z_shift(z):
    return torch.stack((torch.zeros_like(z), torch.zeros_like(z), z))


def patches_at(surfaces, center, commands, shape):
    center = center.double()
    return [s.patch(center - command, shape) for s, command in zip(surfaces, commands)]


@torch.no_grad()
def solve(surfaces, center, commands, shape, original, residual_z):
    def sample(z, patches):
        if not all(p.valid for p in patches):
            return z, patches, z.new_full((), torch.nan), False
        value = patches[0].geo[2] + patches[1].geo[2] + residual_z
        supported = torch.isfinite(value) and all(len(p.nodes) and p.geo.norm() > 0 for p in patches)
        return z, patches, value, supported

    def evaluate(z):
        return sample(z, patches_at(surfaces, center + z_shift(z), commands, shape))

    def converged(point):
        return point[3] and point[2].abs() <= FORCE_TOL

    def accepted(point):
        z, patches = point[:2]
        return z, patches, "boundary" if abs(float(z)) >= float(z.new_tensor(BRACKET)) else "balanced"

    def newton(point):
        z, patches, value, _ = point
        slope = patches[0].stiffness_z + patches[1].stiffness_z
        if not torch.isfinite(slope) or slope.abs() <= 1e-8:
            return None
        return z - value / slope

    center = center.double()
    zero = center.new_zeros(())
    initial = sample(zero, original)
    if converged(initial):
        return accepted(initial)
    samples = [initial]
    proposal = newton(initial) if initial[3] else None
    if proposal is not None and 0 < proposal.abs() <= BRACKET:
        trial = evaluate(proposal)
        if converged(trial):
            return accepted(trial)
        samples.append(trial)

    def refine(lo, hi):
        for _ in range(30):
            best = min((lo, hi), key=lambda p: abs(float(p[2])))
            z = newton(best) if best[3] else None
            if z is None or not lo[0] < z < hi[0]:
                z = (lo[0] + hi[0]) / 2
            if not lo[0] < z < hi[0]:
                break
            trial = evaluate(z)
            if converged(trial):
                return trial
            if trial[2] == 0 or not torch.isfinite(trial[2]):
                break
            if trial[2]*lo[2] > 0:
                lo = trial
            else:
                hi = trial
        return None

    tried = set()
    width = 0.
    while True:
        if width:
            for sign in (-1, 1):
                trial = evaluate(zero.new_tensor(sign * width))
                if converged(trial):
                    return accepted(trial)
                samples.append(trial)
        ordered = sorted(samples, key=lambda p: float(p[0]))
        intervals = ((a,b) for a,b in zip(ordered, ordered[1:]) if a[2]*b[2] < 0)
        for a,b in sorted(intervals, key=lambda ab: max(abs(float(p[0])) for p in ab)):
            key = (float(a[0]), float(b[0]))
            if key not in tried:
                tried.add(key)
                root = refine(a,b)
                if root is not None:
                    return accepted(root)
        if width == BRACKET:
            break
        width = min(2 * width, BRACKET) if width else .05e-3
    return zero, original, "unconverged" if tried else "no_bracket"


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
            at_root = (center.detach() + z_shift(solution)).detach().requires_grad_()
            orientation = rotation.detach().requires_grad_()
            patches = patches_at(surfaces, at_root, commands, orientation)
            balance = patches[0].geo[2] + patches[1].geo[2]
            grads = (torch.autograd.grad(balance, (at_root, orientation), allow_unused=True)
                     if balance.requires_grad else (None, None))
        grad = grads[0] if grads[0] is not None else torch.zeros_like(center)
        scale = torch.where(grad[2].abs() > 1e-8, -upstream / grad[2], 0.)
        return scale * grad, scale, None, None, None, None if grads[1] is None else scale * grads[1]


FORCE_SCALE = 0.01


def supported_load(geo, residual):
    return geo + torch.where((geo == 0).all(dim=1, keepdim=True), 0., residual)


def r2_loads(geom, center, commands, orientation, output, fingers, rest_com):
    with torch.no_grad():
        old = patches_at(geom, center, commands, orientation)
        eligible = bool(center[0] - rest_com[0] > LIFT) and all(
            finger.has_initial_patch for finger in geom)
    residual = torch.stack([FORCE_SCALE * (p.weights[:, None] * output[f["obs"][p.nodes]]).sum(0)
                            for p, f in zip(old, fingers)])
    status = "inactive" if all(p.valid for p in old) else "invalid_patch"
    patches, shift = old, center.new_zeros(())
    if eligible:
        rz = residual[:, 2].sum()
        shift, patches, status = solve(geom, center, commands, orientation, old, rz)
        if status in ("balanced", "boundary"):
            if torch.is_grad_enabled() and (center.requires_grad or rz.requires_grad or orientation.requires_grad):
                if status == "balanced":
                    shift = EquilibriumShift.apply(center, rz, shift, geom, commands, orientation)
                patches = patches_at(geom, center + z_shift(shift), commands, orientation)
    return old, patches, shift, status, torch.stack([p.geo for p in patches]), residual
