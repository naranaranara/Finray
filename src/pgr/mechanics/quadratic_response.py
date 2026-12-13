"""Differentiable QR surface curvature using the sag tangent's Schur complement."""

import torch
import numpy as np


def unit_derivatives(unit, length, first, second):
    """First and second directional derivatives of v / |v|."""
    length_dot = (unit * first).sum(-1, keepdim=True)
    unit_dot = (first - length_dot * unit) / length
    length_ddot = (unit * second + unit_dot * first).sum(-1, keepdim=True)
    unit_ddot = (second - length_ddot * unit - 2 * length_dot * unit_dot) / length
    return unit_dot, unit_ddot


class QuadraticResponse:
    def __init__(self, path, surface_sha256, compliance):
        self.G = compliance
        device = compliance.device
        with np.load(path) as data:
            if data["surface_sha256"].item() != surface_sha256:
                raise ValueError("Quadratic and surface tables have different source meshes or sag states")
            for key in ("tets", "sag", "interior", "observed", "grad", "local", "volume", "inverse"):
                setattr(self, key, torch.as_tensor(data[key], device=device))
            self.mu, self.lam = float(data["mu"]), float(data["lam"])
            for key, rows, cols in (("Ksi", self.observed, self.interior), ("Kis", self.interior, self.observed)):
                matrix = torch.sparse_coo_tensor(data[key + "_ij"], data[key + "_values"],
                                                 (3 * len(rows), 3 * len(cols)), device=device)
                setattr(self, key, matrix.coalesce().to_sparse_csr())
        vertices = self.sag[self.tets]
        self.edges = vertices - vertices[:, :1]
        self.mask = self.sag.new_tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]])
        self.eye = torch.eye(3, dtype=self.sag.dtype, device=device)
        self.length = self.edges[:, 1].norm(dim=-1, keepdim=True)
        self.ex = self.edges[:, 1] / self.length
        normal = torch.linalg.cross(self.edges[:, 1], self.edges[:, 2])
        self.area = normal.norm(dim=-1, keepdim=True)
        self.ez = normal / self.area
        self.frame = torch.stack((self.ex, torch.linalg.cross(self.ez, self.ex), self.ez), dim=1)
        self.local_force = self.elastic((self.edges @ self.frame.mT) * self.mask - self.local)
        self.pairs = torch.triu_indices(9, 9, device=device)
        self.coefficients = None
        if device.type == "cuda":
            try:
                self.coefficients = self.element_coefficients()
            except torch.cuda.OutOfMemoryError:
                # The original QR evaluation also works without the optional table.
                pass

    def elastic(self, local_displacement):
        gradient = local_displacement.mT @ self.grad
        trace = gradient.diagonal(dim1=-2, dim2=-1).sum(-1)
        stress = self.mu * (gradient + gradient.mT) + self.lam * trace[:, None, None] * self.eye
        return -self.volume[:, None, None] * (self.grad @ stress.mT)

    def element_curvature(self, du):
        """Element H[u,u], using edge displacements relative to the first vertex."""
        a, b = du[:, 1], du[:, 2]
        cross = torch.linalg.cross
        ex1, ex2 = unit_derivatives(self.ex, self.length, a, torch.zeros_like(a))
        normal1 = cross(a, self.edges[:, 2]) + cross(self.edges[:, 1], b)
        ez1, ez2 = unit_derivatives(self.ez, self.area, normal1, 2 * cross(a, b))
        ey1 = cross(ez1, self.ex) + cross(self.ez, ex1)
        ey2 = cross(ez2, self.ex) + 2 * cross(ez1, ex1) + cross(self.ez, ex2)
        frame1 = torch.stack((ex1, ey1, ez1), dim=1)
        frame2 = torch.stack((ex2, ey2, ez2), dim=1)
        force1 = self.elastic((du @ self.frame.mT + self.edges @ frame1.mT) * self.mask)
        force2 = self.elastic((2 * du @ frame1.mT + self.edges @ frame2.mT) * self.mask)
        return force2 @ self.frame + 2 * force1 @ frame1 + self.local_force @ frame2

    @torch.no_grad()
    def element_coefficients(self):
        # H[u,u] is quadratic in the nine relative displacement components.
        # Polarization gives the mixed coefficient including its factor of two.
        basis = self.sag.new_zeros(9, 4, 3)
        basis[:, 1:] = torch.eye(9, dtype=basis.dtype, device=basis.device).view(9, 3, 3)
        diagonal = [self.element_curvature(e.unsqueeze(0)) for e in basis]
        coefficients = self.sag.new_empty(len(self.tets), 12, self.pairs.shape[1])
        for column, (i, j) in enumerate(self.pairs.T.tolist()):
            value = diagonal[i]
            if i != j:
                direction = (basis[i] + basis[j]).unsqueeze(0)
                value = self.element_curvature(direction) - diagonal[i] - diagonal[j]
            coefficients[:, :, column] = value.flatten(1)
        return coefficients

    def force_curvature(self, displacement):
        """Assemble the sag-state force Hessian applied twice to the displacement."""
        u = displacement[self.tets]
        du = u - u[:, :1]
        if self.coefficients is None:
            element = self.element_curvature(du)
        else:
            edges = du[:, 1:].reshape(-1, 9)
            products = edges.index_select(1, self.pairs[0]) * edges.index_select(1, self.pairs[1])
            element = torch.bmm(self.coefficients, products.unsqueeze(2))
        return torch.zeros_like(self.sag).index_add(0, self.tets.flatten(), element.reshape(-1, 3))

    def interior_solve(self, rhs):
        return (self.inverse @ rhs.to(self.inverse)).double()

    def __call__(self, surface_displacement):
        # First solve has surface loads only. Recover the interior from its
        # homogeneous block row before evaluating the volume force Hessian.
        surface = surface_displacement.double().reshape(-1, 1)
        interior = -self.interior_solve(self.Kis @ surface)
        u = torch.zeros_like(self.sag)
        u[self.observed] = surface.reshape(-1, 3)
        u[self.interior] = interior.reshape(-1, 3)
        h = self.force_curvature(u)
        condensed = h[self.observed].reshape(-1, 1) - self.Ksi @ self.interior_solve(h[self.interior].reshape(-1, 1))
        return 0.5 * (self.G @ condensed.to(self.G)).reshape_as(surface_displacement)
