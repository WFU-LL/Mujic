"""H1 loss: pure leaf NLL. Factor losses exist only for identity tests / Stage A."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def leaf_nll_per_sample(log_p_leaf: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.long()
    return F.nll_loss(log_p_leaf, target, reduction="none")


def leaf_nll_mean(log_p_leaf: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return leaf_nll_per_sample(log_p_leaf, target).mean()


def root_bce_per_sample(root_logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    y_pos = (target.long() > 0).float()
    return F.binary_cross_entropy_with_logits(root_logit.view(-1).float(), y_pos, reduction="none")


def positive_ce_per_sample(positive_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CE on all rows; callers must multiply by (y>0). Target-1 for y==0 is unused."""
    cond_target = (target.long() - 1).clamp(min=0)
    return F.cross_entropy(positive_logits, cond_target, reduction="none")


def factorized_per_sample(
    root_logit: torch.Tensor,
    positive_logits: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    mask = (target.long() > 0).float()
    return root_bce_per_sample(root_logit, target) + mask * positive_ce_per_sample(
        positive_logits, target
    )


def h1_loss(log_p_leaf: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Phase-1 H1 objective: pure leaf NLL, 1/N mean."""
    return leaf_nll_mean(log_p_leaf, target)


def empty_positive_keep_graph(positive_logits: torch.Tensor) -> torch.Tensor:
    """DDP-safe zero that stays attached to positive_joint_head."""
    return positive_logits.sum() * 0.0


def positive_ce_mean_full_batch(
    positive_logits: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Mean over N, not N_pos. All-negative batch uses keep-graph zero."""
    mask = (target.long() > 0)
    if int(mask.sum().item()) == 0:
        return empty_positive_keep_graph(positive_logits)
    ce = positive_ce_per_sample(positive_logits, target)
    return (ce * mask.float()).sum() / target.numel()


def stage_a_factor_loss(
    root_logit: torch.Tensor,
    positive_logits: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Same 1/N reduction as leaf NLL (for later H2 Stage A)."""
    return factorized_per_sample(root_logit, positive_logits, target).mean()


def loss_bundle(
    outputs: Dict[str, torch.Tensor],
    target: torch.Tensor,
    mode: str = "h1_leaf_nll",
) -> Dict[str, torch.Tensor]:
    target = target.long()
    leaf = leaf_nll_mean(outputs["log_p_leaf"], target)
    root = root_bce_per_sample(outputs["root_logit"], target).mean()
    pos = positive_ce_mean_full_batch(outputs["positive_logits"], target)
    if mode == "h1_leaf_nll":
        total = leaf
    elif mode == "stage_a_factors":
        total = stage_a_factor_loss(outputs["root_logit"], outputs["positive_logits"], target)
    else:
        raise ValueError(f"unknown loss mode: {mode}")
    return {
        "total": total,
        "loss_leaf": leaf,
        "loss_root": root,
        "loss_positive": pos,
    }
