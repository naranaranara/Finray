"""Map finger loads to nodal positions using the sag, linear and quadratic responses."""
import torch


def finger_shapes(surfaces, patches, old, loads, commands, curvatures, row_layout=False):
    responses = []
    # At inference both displacement terms vanish for an exactly zero load.
    # Training still needs the derivative of the linear response at zero.
    deform = [True] * len(loads) if torch.is_grad_enabled() else loads.ne(0).any(dim=1).tolist()
    for s, curvature, patch, original, total, command, active in zip(
            surfaces, curvatures, patches, old, loads, commands, deform):
        support = patch if len(patch.nodes) else original
        shape = s.sag
        if active and len(support.nodes):
            cols = s.dofs(support.nodes)
            if row_layout:
                field = (support.weights.to(total)[:, None] * total).flatten() @ s.response_rows.index_select(0, cols)
                linear = field.reshape_as(s.sag)
            else:
                linear = s.displacement(None, cols, support.weights.to(total), total)
            shape = shape + linear + curvature(linear)
        responses.append((shape + command, total))
    return responses
