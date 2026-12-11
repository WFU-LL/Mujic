"""H1 diagnostic metrics: root / positive-joint / leaf vs gated (not for best selection)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from .constants import POSITIVE_JOINT_ORDER

POS_NAMES = list(POSITIVE_JOINT_ORDER)  # EGFR19, EGFR21, EGFR19_TP53, EGFR21_TP53


def count_dict(values: Sequence[int], labels: Sequence[int]) -> Dict[str, int]:
    c = Counter(int(x) for x in values)
    return {str(k): int(c.get(k, 0)) for k in labels}


def leaf_and_gated_preds(
    root_logit: np.ndarray,
    positive_logits: np.ndarray,
    log_p_leaf: Optional[np.ndarray] = None,
    p_leaf: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """leaf = argmax(p_leaf); gated = 0 if root<=0 else argmax(pos)+1."""
    root = np.asarray(root_logit).reshape(-1)
    pos = np.asarray(positive_logits)
    if pos.ndim != 2 or pos.shape[-1] != 4:
        raise ValueError(f"positive_logits expected [N,4], got {pos.shape}")
    if p_leaf is not None:
        leaf = np.asarray(p_leaf).argmax(axis=-1)
    elif log_p_leaf is not None:
        leaf = np.asarray(log_p_leaf).argmax(axis=-1)
    else:
        raise ValueError("need p_leaf or log_p_leaf")
    root_pos = (root > 0).astype(np.int64)
    pos_cls = pos.argmax(axis=-1) + 1
    gated = np.where(root_pos == 0, 0, pos_cls).astype(np.int64)
    return leaf.astype(np.int64), gated


def positive_conditional_report(
    y: np.ndarray,
    leaf_pred: np.ndarray,
    positive_logits: np.ndarray,
) -> Dict[str, Any]:
    """On EGFR-positive slices/patients: target-1 counts vs pred-1 and 4-logit channel activity."""
    y = np.asarray(y).astype(np.int64)
    leaf_pred = np.asarray(leaf_pred).astype(np.int64)
    pos_logits = np.asarray(positive_logits)
    mask = y > 0
    out: Dict[str, Any] = {
        "n_positive": int(mask.sum()),
        "true_cond_counts": {n: 0 for n in POS_NAMES},
        "pred_cond_counts": {n: 0 for n in POS_NAMES},
        "target_minus_one_counts": {str(i): 0 for i in range(4)},
        "pred_minus_one_counts": {str(i): 0 for i in range(4)},
        "pos_logit_channel_mean_abs": {n: 0.0 for n in POS_NAMES},
        "pos_logit_channel_std": {n: 0.0 for n in POS_NAMES},
    }
    if not bool(mask.any()):
        return out
    y_pos = y[mask]
    pred_pos = leaf_pred[mask]
    # clamp illegal preds (neg leaf on true-pos) out of 0..3 for counting
    true_c = y_pos - 1
    pred_c = np.clip(pred_pos - 1, 0, 3)
    for i, name in enumerate(POS_NAMES):
        out["true_cond_counts"][name] = int((true_c == i).sum())
        out["pred_cond_counts"][name] = int((pred_c == i).sum())
        out["target_minus_one_counts"][str(i)] = int((true_c == i).sum())
        out["pred_minus_one_counts"][str(i)] = int((pred_c == i).sum())
        ch = pos_logits[mask, i]
        out["pos_logit_channel_mean_abs"][name] = float(np.abs(ch).mean())
        out["pos_logit_channel_std"][name] = float(ch.std())
    return out


def positive_joint_four_class_metrics(
    y: np.ndarray,
    leaf_pred: np.ndarray,
) -> Dict[str, Any]:
    """Only true EGFR-positive samples; 4-way Accuracy / Macro-F1 / recall / confusion."""
    y = np.asarray(y).astype(np.int64)
    leaf_pred = np.asarray(leaf_pred).astype(np.int64)
    mask = y > 0
    if not bool(mask.any()):
        return {
            "n": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class_recall": {n: 0.0 for n in POS_NAMES},
            "confusion_matrix": [[0] * 4 for _ in range(4)],
        }
    yt = y[mask] - 1
    yp = leaf_pred[mask]
    # predictions that are class 0 (negative) are wrong for all positive classes
    yp4 = np.where(yp > 0, yp - 1, -1)
    # map illegal -1 to a fifth sink for confusion; report 4x4 on valid preds only via clip for sklearn
    yp_clip = np.clip(yp4, 0, 3)
    acc = float((yp4 == yt).mean())
    macro = float(f1_score(yt, yp_clip, average="macro", labels=[0, 1, 2, 3], zero_division=0))
    recalls = {}
    for i, name in enumerate(POS_NAMES):
        denom = int((yt == i).sum())
        recalls[name] = float(((yt == i) & (yp4 == i)).sum() / denom) if denom else 0.0
    cm = confusion_matrix(yt, yp_clip, labels=[0, 1, 2, 3]).tolist()
    return {
        "n": int(mask.sum()),
        "accuracy": acc,
        "macro_f1": macro,
        "per_class_recall": recalls,
        "confusion_matrix": cm,
        "n_pred_negative_on_positive": int((yp == 0).sum()),
    }


def root_metrics(
    y: np.ndarray,
    root_logit: np.ndarray,
) -> Dict[str, Any]:
    y = np.asarray(y).astype(np.int64)
    root = np.asarray(root_logit).reshape(-1)
    y_bin = (y > 0).astype(np.int64)
    p_pos = 1.0 / (1.0 + np.exp(-root))
    pred = (root > 0).astype(np.int64)
    out: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_bin, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_bin, pred)),
        "f1": float(f1_score(y_bin, pred, zero_division=0)),
        "negative_recall": float(((y_bin == 0) & (pred == 0)).sum() / max(int((y_bin == 0).sum()), 1)),
        "positive_recall": float(((y_bin == 1) & (pred == 1)).sum() / max(int((y_bin == 1).sum()), 1)),
        "pred_positive_rate": float(pred.mean()),
        "true_positive_rate": float(y_bin.mean()),
    }
    try:
        out["auc"] = float(roc_auc_score(y_bin, p_pos))
    except ValueError:
        out["auc"] = float("nan")
    return out


def leaf_vs_gated_report(
    y: np.ndarray,
    leaf_pred: np.ndarray,
    gated_pred: np.ndarray,
    patient_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Patient-level preferred when patient_ids given; else slice-level."""
    y = np.asarray(y).astype(np.int64)
    leaf_pred = np.asarray(leaf_pred).astype(np.int64)
    gated_pred = np.asarray(gated_pred).astype(np.int64)

    def _pack(yt, yl, yg) -> Dict[str, Any]:
        disagree = float((yl != yg).mean()) if len(yl) else 0.0
        return {
            "n": int(len(yt)),
            "leaf_macro_f1": float(f1_score(yt, yl, average="macro", labels=list(range(5)), zero_division=0)),
            "gated_macro_f1": float(f1_score(yt, yg, average="macro", labels=list(range(5)), zero_division=0)),
            "leaf_confusion_matrix": confusion_matrix(yt, yl, labels=list(range(5))).tolist(),
            "gated_confusion_matrix": confusion_matrix(yt, yg, labels=list(range(5))).tolist(),
            "disagree_rate": disagree,
            "note": "gated is diagnostic only; best selection uses leaf patient_macro_f1",
        }

    if patient_ids is None:
        return {"level": "slice", **_pack(y, leaf_pred, gated_pred)}

    # mean-pool is not available here; use majority / first-label + mode of preds per patient
    from collections import defaultdict

    buckets: Dict[str, List[int]] = defaultdict(list)
    order: List[str] = []
    for i, pid in enumerate(patient_ids):
        key = str(pid)
        if key not in buckets:
            order.append(key)
        buckets[key].append(i)
    yt, yl, yg = [], [], []
    for pid in order:
        idx = buckets[pid]
        yt.append(int(y[idx[0]]))
        # patient leaf/gated: majority vote of slice preds (diagnostic; training uses mean-p)
        yl.append(int(Counter(leaf_pred[idx].tolist()).most_common(1)[0][0]))
        yg.append(int(Counter(gated_pred[idx].tolist()).most_common(1)[0][0]))
    return {"level": "patient_majority_vote", **_pack(np.asarray(yt), np.asarray(yl), np.asarray(yg))}


def patient_leaf_vs_gated_from_probs(
    slice_p_leaf: np.ndarray,
    slice_root_logit: np.ndarray,
    slice_positive_logits: np.ndarray,
    slice_labels: np.ndarray,
    patient_ids: Sequence[str],
) -> Dict[str, Any]:
    """Patient mean-pool leaf probs → leaf_pred; mean root / mean pos logits → gated."""
    from collections import defaultdict

    buckets: Dict[str, List[int]] = defaultdict(list)
    order: List[str] = []
    for i, pid in enumerate(patient_ids):
        key = str(pid)
        if key not in buckets:
            order.append(key)
        buckets[key].append(i)
    yt, leaf_p, gated_p = [], [], []
    for pid in order:
        idx = buckets[pid]
        mean_p = slice_p_leaf[idx].mean(axis=0)
        leaf_p.append(int(mean_p.argmax()))
        mean_root = float(np.asarray(slice_root_logit).reshape(-1)[idx].mean())
        mean_pos = slice_positive_logits[idx].mean(axis=0)
        if mean_root <= 0:
            gated_p.append(0)
        else:
            gated_p.append(int(mean_pos.argmax()) + 1)
        yt.append(int(slice_labels[idx[0]]))
    yt_a = np.asarray(yt)
    leaf_a = np.asarray(leaf_p)
    gated_a = np.asarray(gated_p)
    return {
        "level": "patient_mean_pool",
        "n": int(len(yt_a)),
        "leaf_macro_f1": float(f1_score(yt_a, leaf_a, average="macro", labels=list(range(5)), zero_division=0)),
        "gated_macro_f1": float(f1_score(yt_a, gated_a, average="macro", labels=list(range(5)), zero_division=0)),
        "leaf_confusion_matrix": confusion_matrix(yt_a, leaf_a, labels=list(range(5))).tolist(),
        "gated_confusion_matrix": confusion_matrix(yt_a, gated_a, labels=list(range(5))).tolist(),
        "disagree_rate": float((leaf_a != gated_a).mean()) if len(leaf_a) else 0.0,
        "leaf_pred_counts": count_dict(leaf_a, range(5)),
        "gated_pred_counts": count_dict(gated_a, range(5)),
        "true_counts": count_dict(yt_a, range(5)),
        "note": "gated is diagnostic only; best selection uses leaf patient_macro_f1",
    }
