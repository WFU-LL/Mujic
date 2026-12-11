"""Patient-level decode: arithmetic mean of slice leaf probabilities, then argmax."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import torch


def assert_leaf_probs_normalized(p_leaf: torch.Tensor, atol: float = 1e-5) -> None:
    sums = p_leaf.sum(dim=-1)
    if not torch.allclose(sums, torch.ones_like(sums), atol=atol):
        raise AssertionError(f"leaf probs do not sum to 1: {sums}")


def mean_pool_leaf_probs(
    p_leaf: torch.Tensor,
    patient_ids: Sequence[str],
) -> Tuple[List[str], torch.Tensor]:
    if p_leaf.ndim != 2 or p_leaf.size(-1) != 5:
        raise ValueError(f"expected [N,5] leaf probs, got {tuple(p_leaf.shape)}")
    if len(patient_ids) != p_leaf.size(0):
        raise ValueError("patient_ids length must match batch")
    buckets: Dict[str, List[torch.Tensor]] = defaultdict(list)
    order: List[str] = []
    for pid, row in zip(patient_ids, p_leaf):
        key = str(pid)
        if key not in buckets:
            order.append(key)
        buckets[key].append(row)
    pooled = torch.stack([torch.stack(buckets[k], dim=0).mean(dim=0) for k in order], dim=0)
    return order, pooled


def patient_argmax_from_slice_probs(
    p_leaf: torch.Tensor,
    patient_ids: Sequence[str],
) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    """Test-time rule: mean_i p_leaf then argmax. Not log-mean-exp."""
    assert_leaf_probs_normalized(p_leaf)
    pids, pooled = mean_pool_leaf_probs(p_leaf, patient_ids)
    pred = pooled.argmax(dim=-1)
    return pids, pooled, pred


def patient_macro_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = 5,
) -> float:
    yt = torch.as_tensor(list(y_true), dtype=torch.long)
    yp = torch.as_tensor(list(y_pred), dtype=torch.long)
    f1s = []
    for c in range(num_classes):
        tp = int(((yt == c) & (yp == c)).sum())
        fp = int(((yt != c) & (yp == c)).sum())
        fn = int(((yt == c) & (yp != c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec))
    return float(sum(f1s) / num_classes)
