"""Decision heads. Hierarchical path is the only 5-class decoder."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import ARCH_VERSION, LABEL_ORDER, POSITIVE_JOINT_ORDER


class DirectFiveClassHead(nn.Module):
    """B0: flat 5-class head on shared patient feature h. No hierarchy."""

    def __init__(self, feature_dim: int, hidden_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or feature_dim
        self.arch_version = ARCH_VERSION
        self.head_kind = "B0_direct_5class"
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 5),
        )

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.classifier(h)
        log_p_leaf = F.log_softmax(logits, dim=-1)
        p_leaf = log_p_leaf.exp()
        pred = log_p_leaf.argmax(dim=-1)
        return {
            "logits": logits,
            "log_p_leaf": log_p_leaf,
            "p_leaf": p_leaf,
            "pred": pred,
        }


class HierarchicalJointHead(nn.Module):
    """H1: root logit + positive 4-way joint; prediction = argmax(log_p_leaf).

    Does not instantiate final_classifier or independent L2×L3 decoders.
    """

    def __init__(self, feature_dim: int, hidden_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or max(feature_dim // 2, 32)
        self.arch_version = ARCH_VERSION
        self.head_kind = "H1_hierarchical_leaf_nll"
        self.label_order = LABEL_ORDER
        self.positive_joint_order = POSITIVE_JOINT_ORDER
        self.root_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.positive_joint_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )

    def extra_repr(self) -> str:
        return f"arch={self.arch_version}, decode=log_p_leaf, no_final_classifier=True"

    def _build_leaf_log_probs(
        self, root_logit: torch.Tensor, positive_logits: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        a = root_logit.squeeze(-1)
        log_p_negative = F.logsigmoid(-a)
        log_p_positive = F.logsigmoid(a)
        log_p_cond = F.log_softmax(positive_logits, dim=-1)
        log_p_leaf = torch.cat(
            [log_p_negative.unsqueeze(-1), log_p_positive.unsqueeze(-1) + log_p_cond],
            dim=-1,
        )
        p_leaf = log_p_leaf.exp()
        q = log_p_cond.exp()
        return {
            "root_logit": a,
            "positive_logits": positive_logits,
            "log_p_negative": log_p_negative,
            "log_p_positive": log_p_positive,
            "log_p_cond": log_p_cond,
            "p_cond": q,
            "log_p_leaf": log_p_leaf,
            "p_leaf": p_leaf,
            "pred": log_p_leaf.argmax(dim=-1),
            "p_egfr19_given_pos": q[:, 0] + q[:, 2],
            "p_egfr21_given_pos": q[:, 1] + q[:, 3],
            "p_tp53_neg_given_pos": q[:, 0] + q[:, 1],
            "p_tp53_pos_given_pos": q[:, 2] + q[:, 3],
        }

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        if hasattr(self, "final_classifier"):
            raise RuntimeError("final_classifier bypass is forbidden on HierarchicalJointHead")
        root_logit = self.root_head(h)
        positive_logits = self.positive_joint_head(h)
        return self._build_leaf_log_probs(root_logit, positive_logits)

# Paper aliases (MuJIC = B0 direct; MuHiC = H1 hierarchical conditional)
MuJICHead = DirectFiveClassHead
MuHiCHead = HierarchicalJointHead
