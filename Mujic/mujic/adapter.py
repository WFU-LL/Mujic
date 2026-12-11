"""Drop-in replacement for utils.model.Classifier (B0 / H1 only)."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import DirectFiveClassHead, HierarchicalJointHead
from .losses import empty_positive_keep_graph, h1_loss

logger = logging.getLogger(__name__)


class JointLeafClassifier(nn.Module):
    """Same fusion input as Classifier; prediction is log_p_leaf (softmax-equivalent logits)."""

    def __init__(self, input_dim: int, hidden_dim: int = 1024, dropout: float = 0.1, kind: str = "h1"):
        super().__init__()
        kind_map = {"b0": "b0", "h1": "h1", "mujic": "b0", "muhic": "h1"}
        if kind not in kind_map:
            raise ValueError(kind)
        kind = kind_map[kind]
        self.kind = kind
        self.use_hierarchical = kind == "h1"
        self.register_buffer("temperature", torch.tensor(1.0))
        if hidden_dim is None:
            hidden_dim = input_dim // 2
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        feat_dim = hidden_dim // 2
        if kind == "b0":
            self.leaf_head = DirectFiveClassHead(feat_dim, hidden_dim=feat_dim, dropout=dropout)
        else:
            self.leaf_head = HierarchicalJointHead(feat_dim, hidden_dim=feat_dim // 2, dropout=dropout)
        self._last_hierarchical_outputs: Dict[str, torch.Tensor] = {}
        self._last_h_stats: Dict[str, float] = {}
        self._h_checked = False

    def update_temperature(self, new_temperature: float) -> None:
        # Diagnosis / joint path does not temperature-scale logits.
        self.temperature.fill_(1.0)

    def _check_h(self, x: torch.Tensor) -> None:
        if self._h_checked:
            return
        from .train_diag import summarize_h

        was_training = self.feature_extractor.training
        self.feature_extractor.eval()
        with torch.no_grad():
            h_det = self.feature_extractor(x)
        if was_training:
            self.feature_extractor.train()
        self._last_h_stats = summarize_h(h_det)
        self._h_checked = True
        logger.info(
            "classifier input h shape=%s mean=%.6f std=%.6f min=%.6f max=%.6f nan=%s inf=%s mean_pairwise_l2=%.6f",
            tuple(h_det.shape),
            self._last_h_stats["mean"],
            self._last_h_stats["std"],
            self._last_h_stats["min"],
            self._last_h_stats["max"],
            self._last_h_stats["nan"],
            self._last_h_stats["inf"],
            self._last_h_stats["mean_pairwise_l2"],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_h(x)
        h = self.feature_extractor(x)
        packed = self.leaf_head(h)
        self._last_hierarchical_outputs = {"features": h, **packed}
        if self.kind == "b0":
            return packed["logits"]
        return packed["log_p_leaf"]

    @staticmethod
    def _reject_log_prob_logits(logits: torch.Tensor) -> None:
        if logits.ndim != 2 or logits.size(-1) != 5:
            raise RuntimeError(f"B0 CE expected [N,5] logits, got {tuple(logits.shape)}")
        probs = logits.exp()
        if bool((logits <= 0).all().item()) and torch.allclose(probs.sum(-1), torch.ones(logits.size(0), device=logits.device), atol=1e-3):
            raise RuntimeError("B0 CrossEntropyLoss received log-probabilities, not raw logits")

    def compute_hierarchical_loss(self, labels, **_kwargs) -> Tuple[torch.Tensor, dict]:
        if not self._last_hierarchical_outputs:
            raise RuntimeError("forward() must run before compute_hierarchical_loss")
        labels = labels.long()
        outputs = self._last_hierarchical_outputs
        if self.kind == "h1":
            log_p = outputs["log_p_leaf"]
            loss = h1_loss(log_p, labels) + empty_positive_keep_graph(outputs["positive_logits"])
            mode = "h1_leaf_nll"
        else:
            logits = outputs["logits"]
            self._reject_log_prob_logits(logits)
            loss = F.cross_entropy(logits, labels)
            mode = "b0_ce_logits"
        details = {
            "total_loss": float(loss.detach().item()),
            "final_loss": float(loss.detach().item()),
            "leaf_nll": float(loss.detach().item()),
            "conditional_loss": 0.0,
            "alignment_loss": 0.0,
            "confidence_loss": 0.0,
            "loss_mode": mode,
            "h_stats": dict(self._last_h_stats),
        }
        return loss, details


def attach_joint_leaf_classifier(model, kind: str, dropout: float = 0.1) -> JointLeafClassifier:
    old = model.classifier
    input_dim = int(getattr(old, "input_dim", None) or old.feature_extractor[0].in_features)
    hidden_dim = int(getattr(old, "hidden_dim", 1024))
    clf = JointLeafClassifier(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout, kind=kind)
    model.classifier = clf
    patho = getattr(model, "config", None)
    if patho is not None:
        try:
            model.config.MODEL_CONFIG.setdefault("pathology", {})["fuse_logits"] = False
        except Exception:
            pass
    return clf
