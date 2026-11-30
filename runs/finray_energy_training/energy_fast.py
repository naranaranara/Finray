"""Equivalent two-finger energy and detached-sphere penalty for the frozen study."""

import json

import numpy as np
from scipy.sparse.linalg import splu
import torch

from pgr.physics.contact_balance import DeformableStep
from pgr.physics.sofa_free_motion import assemble_frozen_stiffness


class CondensedFinger:
    """Factor the symmetric interior stiffness once in float64."""

    def __init__(self, reference, elements, fixed, free_surface, material):
        density, gravity, young, poisson = material
        position = torch.from_numpy(reference)
        zeros = torch.zeros_like(position)
        mesh = DeformableStep(position, torch.from_numpy(elements), position, zeros,
                              zeros.bool(), zeros, density, young, poisson, zeros)
        stiffness, _ = assemble_frozen_stiffness(mesh)
        vertices = reference[elements]
        volume = np.abs(np.einsum('ij,ij->i', np.cross(vertices[:, 1] - vertices[:, 0],
                             vertices[:, 2] - vertices[:, 0]), vertices[:, 3] - vertices[:, 0])) / 6
        mass = np.zeros(len(reference))
        np.add.at(mass, elements.ravel(), np.repeat(density * volume / 4, 4))
        force = (mass[:, None] * gravity).ravel()
        free = np.ones(len(reference), dtype=bool)
        free[fixed] = False
        interior = free.copy()
        interior[free_surface] = False
        s = (3 * free_surface[:, None] + np.arange(3)).ravel()
        i = np.repeat(interior, 3)
        self.kss = stiffness[s][:, s]
        self.ksi = stiffness[s][:, i]
        self.kis = stiffness[i][:, s]
        self.fs, self.fi = force[s], force[i]
        self.interior = self.factor(stiffness[i][:, i])
        dofs = np.repeat(free, 3)
        sag = np.zeros(reference.size)
        sag[dofs] = self.factor(stiffness[dofs][:, dofs]).solve(force[dofs])
        self.minimum, _ = self.evaluate(sag[s])

    @staticmethod
    def factor(block):
        return splu(block.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.,
                    options={'SymmetricMode': True})

    def evaluate(self, surface):
        interior = self.interior.solve(self.fi - self.kis @ surface)
        resistance = self.kss @ surface + self.ksi @ interior
        energy = 0.5 * surface @ resistance - self.fs @ surface - 0.5 * self.fi @ interior
        return float(energy), resistance - self.fs


class _CondensedEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, displacement, left, right):
        values = displacement.detach().cpu().double().numpy()
        n = len(left.fs)
        a, da = left.evaluate(values[:n])
        b, db = right.evaluate(values[n:])
        ctx.save_for_backward(torch.from_numpy(np.concatenate((da, db))).to(displacement))
        return displacement.new_tensor([a, b])

    @staticmethod
    def backward(ctx, weights):
        (gradient,) = ctx.saved_tensors
        return gradient.reshape(2, -1).mul(weights[:, None]).reshape(-1), None, None


class PhysicsLoss:
    """One pair of factors shared by the TRAIN cases with matching material and mesh."""

    def __init__(self, cases, device, *, d0, stiffness):
        if not cases or any(case.metadata['split'] != 'train' for case in cases.values()):
            raise ValueError('Energy preparation requires audited TRAIN trajectories')
        expected = None
        for case in cases.values():
            raw = case.metadata['arrays']
            meta = raw.folder / 'source_metadata'
            config = json.loads((meta / 'common_config.json').read_text(encoding='utf-8'))
            model = config['effective_sofa_model']
            material = (config['material_density_kg_m3'], np.array(config['gravity_m_s2'], dtype=np.float64),
                        model['young_pa'], model['poisson'])
            with np.load(meta / 'reference.npz', allow_pickle=False) as archive:
                hands = [tuple(archive[f'{side}_{key}'] for key in ('X_m', 'tetrahedra', 'constrained_indices'))
                         + (raw.geometry[f'{side}_surface_indices'],) for side in ('left', 'right')]
            values = (*hands[0], *hands[1], *material)
            if expected is None:
                expected = values
            elif any(not np.array_equal(a, b) for a, b in zip(expected, values)):
                raise ValueError('TRAIN case does not match the shared finger geometry, material and gravity')

        fingers, references, indices, roles = [], [], [], []
        first_node = 0
        for role, (reference, elements, fixed, surface) in enumerate(hands):
            free_rows = np.flatnonzero(~np.isin(surface, fixed))
            fingers.append(CondensedFinger(reference, elements.astype(np.int64), fixed, surface[free_rows], material))
            references.append(reference[surface[free_rows]])
            indices.append(first_node + free_rows)
            roles.append(np.full(len(free_rows), role, dtype=np.int64))
            first_node += len(surface)
        if len(hands[0][-1]) != len(hands[1][-1]) or len(fingers[0].fs) != len(fingers[1].fs):
            raise ValueError('The frozen study requires matched left and right surface layouts')
        for case in cases.values():
            labels = case.problem.body_id.detach().cpu().numpy()
            count = len(hands[0][-1])
            if not (np.all(labels[:count] == 0) and np.all(labels[count:first_node] == 1)
                    and np.all(labels[first_node:] == 2)):
                raise ValueError('Expected the established left, right and sphere node ordering')
        self.left, self.right = fingers
        self.finger_count = first_node
        self.free_rows = torch.from_numpy(np.concatenate(indices)).to(device)
        self.roles = torch.from_numpy(np.concatenate(roles)).to(device)
        self.reference = torch.from_numpy(np.concatenate(references)).to(device=device, dtype=torch.float32)
        self.minimum = torch.tensor([finger.minimum for finger in fingers], device=device, dtype=torch.float32)
        self.d0, self.stiffness = d0, stiffness

    def __call__(self, position, translation, center, radius):
        fingers = position[:self.finger_count]
        displacement = fingers.index_select(0, self.free_rows) - self.reference
        displacement = displacement - translation.index_select(0, self.roles)
        energies = _CondensedEnergy.apply(displacement.reshape(-1), self.left, self.right) - self.minimum
        gap = torch.linalg.norm(fingers - center.detach(), dim=-1) - radius
        penalties = 0.5 * self.stiffness * torch.relu(self.d0 - gap).square().reshape(2, -1).sum(dim=1)
        return (energies[0] + energies[1]) + (penalties[0] + penalties[1])
