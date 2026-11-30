"""Preserved PGR reductions, scores and frozen pair supervision."""
import torch

EPS = 1.0e-12


def offset_shell_score(
    gap: torch.Tensor,
    active_radius: torch.Tensor,
    valid: torch.Tensor,
    mode: str = "smoothstep",
    eps: float = EPS,
) -> torch.Tensor:
    if mode == "linear":
        score = (1.0 - gap / active_radius.clamp_min(eps)).clamp(0.0, 1.0)
    elif mode == "smoothstep":
        s = (gap / (active_radius + eps)).clamp(0.0, 1.0)
        score = 1.0 - 3.0 * s.square() + 2.0 * s.square() * s
    else:
        raise ValueError(f"Unsupported offset-shell score: {mode}")
    return torch.where(valid, score, torch.zeros_like(score)).detach()


def pair_relative_prg_loss(
    *,
    pred_position: torch.Tensor,
    target_position: torch.Tensor,
    current_position: torch.Tensor,
    position_std: torch.Tensor,
    node_mask: torch.Tensor,
    pair_opponent_offset: torch.Tensor,
    pair_weight: torch.Tensor,
    pair_gap: torch.Tensor,
    pair_normal: torch.Tensor,
    pair_active_radius: torch.Tensor,
    pair_valid: torch.Tensor,
    lambda_prg: float,
    closing_weight: float,
    score_mode: str = "smoothstep",
    eps: float = EPS,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Coordinate MSE plus cached pair-gap and one-sided excess-closing terms."""
    base_per_node = ((pred_position - target_position) / position_std).square().mean(dim=-1)
    if not bool(torch.any(node_mask)):
        zero_loss = pred_position.sum() * 0.0
        return (
            zero_loss,
            {
                "base_position_loss": zero_loss.detach(),
                "pair_gap_penalty": zero_loss.detach(),
                "closing_penalty": zero_loss.detach(),
                "pair_penalty_ratio": zero_loss.detach(),
                "active_pair_fraction": zero_loss.detach(),
                "relative_gap_mae": zero_loss.detach(),
                "excess_closing_mean": zero_loss.detach(),
            },
        )
    base_loss = base_per_node[node_mask].mean()
    zero = torch.zeros((), device=pred_position.device)
    metrics = {
        "base_position_loss": base_loss.detach(),
        "pair_gap_penalty": zero,
        "closing_penalty": zero,
        "pair_penalty_ratio": zero,
        "active_pair_fraction": zero,
        "relative_gap_mae": zero,
        "excess_closing_mean": zero,
    }
    if float(lambda_prg) <= 0.0:
        return base_loss, metrics

    device = pred_position.device
    dtype = pred_position.dtype
    node_count = int(pred_position.shape[0])
    offsets = pair_opponent_offset.to(device=device, dtype=torch.long)
    weights = pair_weight.to(device=device, dtype=dtype).detach()
    gap = pair_gap.to(device=device, dtype=dtype).detach()
    normal = pair_normal.to(device=device, dtype=dtype)
    radius = pair_active_radius.to(device=device, dtype=dtype).detach()
    valid = pair_valid.to(device=device, dtype=torch.bool)
    if gap.ndim != 2 or offsets.shape != (*gap.shape, 3):
        raise ValueError("Pair cache must contain gap [N,K] and offset [N,K,3].")

    source = torch.arange(node_count, device=device).view(-1, 1, 1)
    opponents = source + offsets
    support = weights.abs() > 1.0e-7
    support_ok = (~support) | ((opponents >= 0) & (opponents < node_count))
    normal_norm = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    valid = (
        valid
        & node_mask[:, None]
        & torch.isfinite(gap)
        & torch.isfinite(radius)
        & (radius > eps)
        & torch.isfinite(normal_norm.squeeze(-1))
        & (normal_norm.squeeze(-1) > eps)
        & torch.isfinite(weights).all(dim=-1)
        & support_ok.all(dim=-1)
    )
    unit_normal = (normal / normal_norm.clamp_min(eps)).detach()
    score = offset_shell_score(gap, radius, valid, mode=score_mode, eps=eps)
    active = valid & (score > 0)
    valid_count = valid.float().sum().clamp_min(1.0)
    metrics["active_pair_fraction"] = (active.float().sum() / valid_count).detach()
    if not bool(torch.any(active)):
        return base_loss, metrics

    active_source, active_slot = torch.nonzero(active, as_tuple=True)
    active_offsets = offsets[active_source, active_slot]
    active_weights = weights[active_source, active_slot]
    active_opponents = active_source[:, None] + active_offsets
    active_normal = unit_normal[active_source, active_slot]
    active_score = score[active_source, active_slot]

    pred_displacement = pred_position - current_position
    target_displacement = target_position - current_position
    pred_opponent = (pred_displacement[active_opponents] * active_weights.unsqueeze(-1)).sum(
        dim=1
    )
    target_opponent = (
        target_displacement[active_opponents] * active_weights.unsqueeze(-1)
    ).sum(dim=1)
    pred_relative = pred_displacement[active_source] - pred_opponent
    target_relative = target_displacement[active_source] - target_opponent
    cached_gap = gap[active_source, active_slot]
    pred_gap = cached_gap + (pred_relative * active_normal).sum(dim=-1)
    target_gap = cached_gap + (target_relative * active_normal).sum(dim=-1)

    normal_std = torch.sqrt(((active_normal * position_std) ** 2).sum(dim=-1))
    pair_std = normal_std * torch.sqrt(1.0 + active_weights.square().sum(dim=-1))
    pair_std = pair_std.clamp_min(eps)
    gap_error = (pred_gap - target_gap) / pair_std
    excess = torch.relu(target_gap - pred_gap)
    closing_error = excess / pair_std
    gap_penalty = active_score * gap_error.square() / float(pred_position.shape[-1])
    closing_penalty = active_score * closing_error.square() / float(pred_position.shape[-1])

    pair_count = torch.zeros(node_count, device=device, dtype=dtype).scatter_add(
        0, active_source, torch.ones_like(gap_penalty)
    )
    gap_sum = torch.zeros(node_count, device=device, dtype=dtype).scatter_add(
        0, active_source, gap_penalty
    )
    closing_sum = torch.zeros(node_count, device=device, dtype=dtype).scatter_add(
        0, active_source, closing_penalty
    )
    denominator = pair_count.clamp_min(1.0)
    gap_per_node = gap_sum / denominator
    closing_per_node = closing_sum / denominator
    combined = gap_per_node + float(closing_weight) * closing_per_node
    loss = (base_per_node[node_mask] + float(lambda_prg) * combined[node_mask]).mean()

    gap_mean = gap_per_node[node_mask].mean()
    closing_mean = closing_per_node[node_mask].mean()
    combined_mean = gap_mean + float(closing_weight) * closing_mean
    metrics.update(
        {
            "pair_gap_penalty": gap_mean.detach(),
            "closing_penalty": closing_mean.detach(),
            "pair_penalty_ratio": (
                float(lambda_prg) * combined_mean / base_loss.clamp_min(eps)
            ).detach(),
            "relative_gap_mae": torch.abs(pred_gap - target_gap).mean().detach(),
            "excess_closing_mean": excess.mean().detach(),
        }
    )
    return loss, metrics
