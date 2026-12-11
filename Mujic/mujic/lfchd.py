"""Leaf-First Consistent Hierarchical Decoding (LFCHD).

Post-hoc hierarchical *interpretation* of a flat five-class probability vector
p = (p0,...,p4) over
  {negative, EGFR19, EGFR21, EGFR19_TP53, EGFR21_TP53}.

No new classification head is introduced. Leaf argmax predictions are unchanged:
hierarchical factors are derived from the leaf simplex and reconstruct it
exactly (up to floating-point roundoff).

Hierarchy (positive-conditional):
  P(+) = 1 - p0
  P(EGFR19 | +) = (p1 + p3) / P(+)
  P(EGFR21 | +) = (p2 + p4) / P(+)
  P(TP53+ | +)  = (p3 + p4) / P(+)
  P(TP53- | +)  = (p1 + p2) / P(+)

Reconstruction uses leaf-conditional shares on the positive branch:
  q_k|+ = p_k / P(+)  for k in {1,2,3,4}
  p0' = 1 - P(+)
  p_k' = P(+) * q_k|+
which is algebraically identical to the (renormalized) leaf vector.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np

LABEL_ORDER = (
    "negative",
    "EGFR19",
    "EGFR21",
    "EGFR19_TP53",
    "EGFR21_TP53",
)

ArrayLike = Union[np.ndarray, Sequence[float]]


def _as_prob_matrix(p: ArrayLike) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[-1] != 5:
        raise ValueError(f"expected [...,5] leaf probs, got shape {arr.shape}")
    return arr


def renormalize_leaf_probs(p: ArrayLike, *, atol: float = 1e-8) -> np.ndarray:
    """Return row-normalized leaf probabilities (copy)."""
    arr = _as_prob_matrix(p)
    if not np.isfinite(arr).all():
        raise ValueError("leaf probabilities contain non-finite values")
    if (arr < -atol).any():
        raise ValueError("leaf probabilities contain negatives")
    arr = np.clip(arr, 0.0, None)
    sums = arr.sum(axis=-1, keepdims=True)
    if (sums <= 0).any():
        raise ValueError("leaf probability rows must have positive sum")
    return arr / sums


def leaf_first_hierarchy(
    p: ArrayLike,
    *,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Derive LFCHD hierarchical factors and exact reconstruction.

    Parameters
    ----------
    p:
        Leaf probabilities, shape [5] or [N, 5], order = LABEL_ORDER.
    eps:
        Floor for P(+) when forming positive-conditional ratios.

    Returns
    -------
    dict of ndarray with batch dimension [N] or [N, K].
    """
    leaf = renormalize_leaf_probs(p)
    p0, p1, p2, p3, p4 = (leaf[:, i] for i in range(5))
    p_pos = 1.0 - p0
    denom = np.maximum(p_pos, eps)

    q_leaf = np.stack([p1, p2, p3, p4], axis=-1) / denom[:, None]
    # When P(+)=0, define positive-conditionals as zeros (no mass on +).
    zero_pos = p_pos <= eps
    q_leaf = np.where(zero_pos[:, None], 0.0, q_leaf)

    p_egfr19_given_pos = (p1 + p3) / denom
    p_egfr21_given_pos = (p2 + p4) / denom
    p_tp53_pos_given_pos = (p3 + p4) / denom
    p_tp53_neg_given_pos = (p1 + p2) / denom
    for name, vec in (
        ("egfr19", p_egfr19_given_pos),
        ("egfr21", p_egfr21_given_pos),
        ("tp53+", p_tp53_pos_given_pos),
        ("tp53-", p_tp53_neg_given_pos),
    ):
        vec = np.where(zero_pos, 0.0, vec)
        if name == "egfr19":
            p_egfr19_given_pos = vec
        elif name == "egfr21":
            p_egfr21_given_pos = vec
        elif name == "tp53+":
            p_tp53_pos_given_pos = vec
        else:
            p_tp53_neg_given_pos = vec

    reconstructed = np.stack(
        [
            1.0 - p_pos,
            p_pos * q_leaf[:, 0],
            p_pos * q_leaf[:, 1],
            p_pos * q_leaf[:, 2],
            p_pos * q_leaf[:, 3],
        ],
        axis=-1,
    )
    # Numerical cleanup
    reconstructed = np.clip(reconstructed, 0.0, None)
    reconstructed = reconstructed / reconstructed.sum(axis=-1, keepdims=True)

    leaf_pred = leaf.argmax(axis=-1)
    recon_pred = reconstructed.argmax(axis=-1)
    max_abs = np.max(np.abs(reconstructed - leaf), axis=-1)

    return {
        "leaf": leaf,
        "p_negative": p0,
        "p_positive": p_pos,
        "q_EGFR19_given_positive_leaf": q_leaf[:, 0],
        "q_EGFR21_given_positive_leaf": q_leaf[:, 1],
        "q_EGFR19_TP53_given_positive_leaf": q_leaf[:, 2],
        "q_EGFR21_TP53_given_positive_leaf": q_leaf[:, 3],
        "p_EGFR19_subtype_given_positive": p_egfr19_given_pos,
        "p_EGFR21_subtype_given_positive": p_egfr21_given_pos,
        "p_TP53_negative_given_positive": p_tp53_neg_given_pos,
        "p_TP53_positive_given_positive": p_tp53_pos_given_pos,
        "reconstructed": reconstructed,
        "leaf_pred": leaf_pred,
        "reconstructed_pred": recon_pred,
        "prediction_unchanged": leaf_pred == recon_pred,
        "reconstruction_max_abs_diff": max_abs,
    }


def assert_lfchd_consistency(
    p: ArrayLike,
    *,
    atol: float = 1e-12,
    pred_must_match: bool = True,
) -> Dict[str, Any]:
    """Hard checks: reconstruction ≈ leaf; optional prediction identity."""
    out = leaf_first_hierarchy(p)
    leaf = out["leaf"]
    recon = out["reconstructed"]
    max_abs = float(np.max(np.abs(recon - leaf)))
    if max_abs > atol:
        raise AssertionError(f"LFCHD reconstruction max_abs={max_abs} > atol={atol}")
    if pred_must_match and not bool(np.all(out["prediction_unchanged"])):
        raise AssertionError("LFCHD changed leaf argmax predictions")
    # Hierarchy marginal identities
    p_pos = out["p_positive"]
    s19 = out["p_EGFR19_subtype_given_positive"] + out["p_EGFR21_subtype_given_positive"]
    s53 = out["p_TP53_negative_given_positive"] + out["p_TP53_positive_given_positive"]
    mask = p_pos > 1e-12
    if mask.any():
        if not np.allclose(s19[mask], 1.0, atol=1e-9):
            raise AssertionError("EGFR19|+/EGFR21|+ do not sum to 1 on positives")
        if not np.allclose(s53[mask], 1.0, atol=1e-9):
            raise AssertionError("TP53±|+ do not sum to 1 on positives")
    return {
        "n": int(leaf.shape[0]),
        "max_abs_diff": max_abs,
        "n_pred_changed": int((~out["prediction_unchanged"]).sum()),
        "passed": True,
    }


def lfchd_row_records(
    *,
    patient_ids: Sequence[str],
    true_labels: Sequence[int],
    leaf_probs: ArrayLike,
    label_names: Sequence[str] = LABEL_ORDER,
) -> list[Dict[str, Any]]:
    """Build CSV-oriented row dicts for an ensemble leaf probability table."""
    leaf = renormalize_leaf_probs(leaf_probs)
    raw = _as_prob_matrix(leaf_probs)
    raw_sums = raw.sum(axis=-1)
    out = leaf_first_hierarchy(leaf)
    rows: list[Dict[str, Any]] = []
    for i, pid in enumerate(patient_ids):
        y = int(true_labels[i])
        pred = int(out["leaf_pred"][i])
        rpred = int(out["reconstructed_pred"][i])
        rows.append(
            {
                "patient_id": str(pid),
                "true_label": y,
                "true_label_name": label_names[y],
                "ensemble_pred_label": pred,
                "ensemble_pred_name": label_names[pred],
                "ensemble_sum_before_normalization": float(raw_sums[i]),
                "p_negative": float(out["leaf"][i, 0]),
                "p_EGFR19": float(out["leaf"][i, 1]),
                "p_EGFR21": float(out["leaf"][i, 2]),
                "p_EGFR19_TP53": float(out["leaf"][i, 3]),
                "p_EGFR21_TP53": float(out["leaf"][i, 4]),
                "p_positive": float(out["p_positive"][i]),
                "q_EGFR19_given_positive_leaf": float(
                    out["q_EGFR19_given_positive_leaf"][i]
                ),
                "q_EGFR21_given_positive_leaf": float(
                    out["q_EGFR21_given_positive_leaf"][i]
                ),
                "q_EGFR19_TP53_given_positive_leaf": float(
                    out["q_EGFR19_TP53_given_positive_leaf"][i]
                ),
                "q_EGFR21_TP53_given_positive_leaf": float(
                    out["q_EGFR21_TP53_given_positive_leaf"][i]
                ),
                "p_EGFR19_subtype_given_positive": float(
                    out["p_EGFR19_subtype_given_positive"][i]
                ),
                "p_EGFR21_subtype_given_positive": float(
                    out["p_EGFR21_subtype_given_positive"][i]
                ),
                "p_TP53_negative_given_positive": float(
                    out["p_TP53_negative_given_positive"][i]
                ),
                "p_TP53_positive_given_positive": float(
                    out["p_TP53_positive_given_positive"][i]
                ),
                "reconstructed_p_negative": float(out["reconstructed"][i, 0]),
                "reconstructed_p_EGFR19": float(out["reconstructed"][i, 1]),
                "reconstructed_p_EGFR21": float(out["reconstructed"][i, 2]),
                "reconstructed_p_EGFR19_TP53": float(out["reconstructed"][i, 3]),
                "reconstructed_p_EGFR21_TP53": float(out["reconstructed"][i, 4]),
                "reconstructed_pred_label": rpred,
                "prediction_unchanged": bool(out["prediction_unchanged"][i]),
                "reconstruction_max_abs_diff": float(
                    out["reconstruction_max_abs_diff"][i]
                ),
            }
        )
    return rows


def apply_lfchd_to_ensemble_csv(
    ensemble_csv: str,
    out_csv: str,
    *,
    prob_cols: Optional[Sequence[str]] = None,
) -> Mapping[str, Any]:
    """Read B0 ensemble patient probs CSV → write full LFCHD table; return summary."""
    import pandas as pd
    from sklearn.metrics import f1_score

    df = pd.read_csv(ensemble_csv)
    cols = list(prob_cols) if prob_cols is not None else [f"prob_{i}" for i in range(5)]
    probs = df[cols].to_numpy(dtype=np.float64)
    rows = lfchd_row_records(
        patient_ids=df["patient_id"].astype(str).tolist(),
        true_labels=df["true_label"].astype(int).tolist(),
        leaf_probs=probs,
    )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    y = out_df["true_label"].to_numpy()
    pred = out_df["ensemble_pred_label"].to_numpy()
    summary = {
        "n_patients": int(len(out_df)),
        "macro_f1": float(
            f1_score(y, pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)
        ),
        "n_prediction_unchanged": int(out_df["prediction_unchanged"].sum()),
        "max_reconstruction_abs_diff": float(
            out_df["reconstruction_max_abs_diff"].max()
        ),
        "out_csv": out_csv,
    }
    assert_lfchd_consistency(probs, atol=1e-12)
    return summary
