"""Preserved PGR reductions, scores and frozen pair supervision."""
from dataclasses import dataclass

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


@dataclass(frozen=True)
class PGRPairs:
    source: torch.Tensor
    opponents: torch.Tensor
    weights: torch.Tensor
    normal: torch.Tensor
    score: torch.Tensor
    gap: torch.Tensor
    target_gap: torch.Tensor
    std: torch.Tensor
    denominator: torch.Tensor


@dataclass(frozen=True)
class PGRSupervision:
    target: torch.Tensor
    anchor: torch.Tensor
    position_std: torch.Tensor
    nodes: torch.Tensor
    active_fraction: torch.Tensor
    pairs: PGRPairs | None = None


def prepare_pgr_loss(
    *,
    position_like: torch.Tensor,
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
    score_mode: str = "smoothstep",
    eps: float = EPS,
) -> PGRSupervision:
    """Prepare the fixed target and active pairs for repeated predictions."""
    nodes = node_mask.nonzero(as_tuple=True)[0]
    device, dtype = position_like.device, position_like.dtype
    if not nodes.numel() or float(lambda_prg) <= 0.0:
        return PGRSupervision(target_position, current_position, position_std, nodes,
                              torch.zeros((), device=device))

    node_count = position_like.shape[0]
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
    active_fraction = (active.float().sum() / valid_count).detach()
    active_source, active_slot = torch.nonzero(active, as_tuple=True)
    if not active_source.numel():
        return PGRSupervision(target_position, current_position, position_std, nodes, active_fraction)
    active_offsets = offsets[active_source, active_slot]
    active_weights = weights[active_source, active_slot]
    active_opponents = active_source[:, None] + active_offsets
    active_normal = unit_normal[active_source, active_slot]
    active_score = score[active_source, active_slot]

    target_displacement = target_position - current_position
    target_opponent = (
        target_displacement[active_opponents] * active_weights.unsqueeze(-1)
    ).sum(dim=1)
    target_relative = target_displacement[active_source] - target_opponent
    cached_gap = gap[active_source, active_slot]
    target_gap = cached_gap + (target_relative * active_normal).sum(dim=-1)

    normal_std = torch.sqrt(((active_normal * position_std) ** 2).sum(dim=-1))
    pair_std = normal_std * torch.sqrt(1.0 + active_weights.square().sum(dim=-1))
    pair_std = pair_std.clamp_min(eps)
    pair_count = torch.zeros(node_count, device=device, dtype=dtype).scatter_add(
        0, active_source, torch.ones_like(active_score)
    )
    pairs = PGRPairs(active_source, active_opponents, active_weights, active_normal,
                     active_score, cached_gap, target_gap, pair_std, pair_count.clamp_min(1.0))
    return PGRSupervision(target_position, current_position, position_std, nodes, active_fraction, pairs)


def prepared_pgr_loss(
    pred_position: torch.Tensor,
    supervision: PGRSupervision,
    lambda_prg: float,
    closing_weight: float,
    eps: float = EPS,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Evaluate the original reductions using the prepared target geometry."""
    nodes = supervision.nodes
    if nodes.numel():
        base_per_node = ((pred_position - supervision.target) / supervision.position_std).square().mean(dim=-1)
        base_masked = base_per_node.index_select(0, nodes)
        base_loss = base_masked.mean()
        zero = torch.zeros((), device=pred_position.device)
    else:
        base_loss = pred_position.sum() * 0.0
        zero = base_loss.detach()
    metrics = {
        "base_position_loss": base_loss.detach(),
        "pair_gap_penalty": zero,
        "closing_penalty": zero,
        "pair_penalty_ratio": zero,
        "active_pair_fraction": supervision.active_fraction if nodes.numel() else zero,
        "relative_gap_mae": zero,
        "excess_closing_mean": zero,
    }
    pairs = supervision.pairs
    if pairs is None:
        return base_loss, metrics

    pred_displacement = pred_position - supervision.anchor
    pred_opponent = (pred_displacement[pairs.opponents] * pairs.weights.unsqueeze(-1)).sum(dim=1)
    pred_relative = pred_displacement[pairs.source] - pred_opponent
    pred_gap = pairs.gap + (pred_relative * pairs.normal).sum(dim=-1)
    gap_error = (pred_gap - pairs.target_gap) / pairs.std
    excess = torch.relu(pairs.target_gap - pred_gap)
    closing_error = excess / pairs.std
    gap_penalty = pairs.score * gap_error.square() / float(pred_position.shape[-1])
    closing_penalty = pairs.score * closing_error.square() / float(pred_position.shape[-1])
    gap_sum = pred_position.new_zeros(len(pred_position)).scatter_add(
        0, pairs.source, gap_penalty
    )
    closing_sum = pred_position.new_zeros(len(pred_position)).scatter_add(
        0, pairs.source, closing_penalty
    )
    gap_per_node = gap_sum / pairs.denominator
    closing_per_node = closing_sum / pairs.denominator
    combined = gap_per_node + float(closing_weight) * closing_per_node
    loss = (base_masked + float(lambda_prg) * combined.index_select(0, nodes)).mean()

    gap_mean = gap_per_node.index_select(0, nodes).mean()
    closing_mean = closing_per_node.index_select(0, nodes).mean()
    combined_mean = gap_mean + float(closing_weight) * closing_mean
    metrics.update(
        {
            "pair_gap_penalty": gap_mean.detach(),
            "closing_penalty": closing_mean.detach(),
            "pair_penalty_ratio": (
                float(lambda_prg) * combined_mean / base_loss.clamp_min(eps)
            ).detach(),
            "relative_gap_mae": torch.abs(pred_gap - pairs.target_gap).mean().detach(),
            "excess_closing_mean": excess.mean().detach(),
        }
    )
    return loss, metrics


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
    """Coordinate MSE plus pair-gap and one-sided excess-closing terms."""
    supervision = prepare_pgr_loss(
        position_like=pred_position, target_position=target_position,
        current_position=current_position, position_std=position_std, node_mask=node_mask,
        pair_opponent_offset=pair_opponent_offset, pair_weight=pair_weight,
        pair_gap=pair_gap, pair_normal=pair_normal, pair_active_radius=pair_active_radius,
        pair_valid=pair_valid, lambda_prg=lambda_prg, score_mode=score_mode, eps=eps,
    )
    return prepared_pgr_loss(pred_position, supervision, lambda_prg, closing_weight, eps)
