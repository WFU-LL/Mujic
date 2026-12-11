"""Helpers for Trainer / eval patient aggregation."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .decode import patient_macro_f1


def _as_pid_list(patient_ids: Any, n: int) -> List[str]:
    if patient_ids is None:
        return [str(i) for i in range(n)]
    if hasattr(patient_ids, "tolist"):
        raw = patient_ids.tolist()
    else:
        raw = list(patient_ids)
    if len(raw) != n:
        return [str(x) for x in raw] + [f"missing_{i}" for i in range(max(0, n - len(raw)))]
    return [str(x) for x in raw]


def patient_select_metrics(
    slice_probs: np.ndarray,
    slice_labels: np.ndarray,
    patient_ids: Sequence[str],
) -> Dict[str, float]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    order: List[str] = []
    for i, pid in enumerate(patient_ids):
        if pid not in buckets:
            order.append(pid)
        buckets[pid].append(i)
    y_true = []
    y_pred = []
    for pid in order:
        idx = buckets[pid]
        mean_p = slice_probs[idx].mean(axis=0)
        y_pred.append(int(mean_p.argmax()))
        y_true.append(int(slice_labels[idx[0]]))
    return {
        "macro_f1": patient_macro_f1(y_true, y_pred),
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "n_patients": float(len(order)),
    }


def count_patients_by_class(dataset) -> Dict[int, int]:
    ds = dataset
    for attr in ("dataset", "base_dataset"):
        inner = getattr(ds, attr, None)
        if inner is not None and inner is not ds:
            ds = inner
    df = getattr(ds, "df", None)
    if df is None:
        df = getattr(ds, "data", None)
    if df is None:
        return {}
    pid_col = "patient_id" if "patient_id" in df.columns else None
    lab_col = "label" if "label" in df.columns else None
    if pid_col is None or lab_col is None:
        return {}
    sub = df[[pid_col, lab_col]].drop_duplicates(subset=[pid_col])
    counts: Counter = Counter(int(x) for x in sub[lab_col].tolist())
    return {int(k): int(v) for k, v in sorted(counts.items())}
