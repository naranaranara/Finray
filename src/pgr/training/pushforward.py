"""Random no-grad prefix and one differentiable terminal transition."""
import torch
from pgr.inference import predict_step
from pgr.losses.pgr import pair_relative_prg_loss


def sample_windows(trajectories, depths, rng, q0_probability=0.4):
    windows = []
    for case, t in enumerate(trajectories):
        for start in range(len(t.conditions)):
            feasible = [q for q in depths if q > 0 and start + q < len(t.conditions)]
            # Exact VG feasible-first RNG rule.
            zero = not feasible or rng.random() < q0_probability
            q = 0 if zero else rng.choice(feasible)
            windows.append((case, start, q))
    rng.shuffle(windows)
    return windows


def transition_loss(
    model,
    trajectory,
    start,
    q,
    normalization,
    lambda_position=3.0,
    lambda_prg=0.5,
    closing_weight=1.0,
):
    t = trajectory
    if not t.labeled:
        raise ValueError("Baseline PGR training requires labeled trajectories")
    if start < 0 or q < 0 or start + q >= len(t.conditions):
        raise IndexError("Pushforward crosses simulation boundary")
    end = start + q
    timing = {}
    prefix_times = []
    state = t.states[start].detached()
    first = start
    with torch.no_grad():
        for step in range(first, end):
            info = {}
            state = predict_step(
                model, t.problem, state, t.conditions[step], normalization, info
            ).detached()
            prefix_times.append(info)
    state = state.detached()
    predicted = predict_step(model, t.problem, state, t.conditions[end], normalization, timing)
    if not torch.isfinite(predicted.q).all():
        raise FloatingPointError("Nonfinite GNN output")
    losses = {}
    details = dict(
        pushforward_q=q,
        terminal_step=end,
        prefix_steps=end - first,
        simulation_id=t.problem.simulation_id,
        **timing
    )
    for key in ["graph_s", "network_forward_s", "inference_total_s"]:
        details[key] += sum(x[key] for x in prefix_times)
    if t.labeled:
        cache = t.references[end].validate(len(predicted.q))
        target = t.targets[end]
        loss, metrics = pair_relative_prg_loss(
            pred_position=predicted.q,
            target_position=target.next_q,
            current_position=cache.anchor_q,
            position_std=normalization.values[1][:3],
            node_mask=target.node_mask,
            pair_opponent_offset=cache.opponent_offset,
            pair_weight=cache.weight,
            pair_gap=cache.gap,
            pair_normal=cache.normal,
            pair_active_radius=cache.active_radius,
            pair_valid=cache.valid,
            lambda_prg=lambda_prg,
            closing_weight=closing_weight,
        )
        if not target.node_mask.any():
            raise ValueError("Empty supervision mask")
        losses["pgr"] = lambda_position * loss
        details.update({k: float(v) for k, v in metrics.items()})
    return losses, details, predicted
