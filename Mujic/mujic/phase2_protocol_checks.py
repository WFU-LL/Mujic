"""Phase-2 protocol guards (DRAFT_NOT_EXECUTED). No training, no test-set I/O."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .decode import patient_macro_f1

ROOT = Path(__file__).resolve().parents[4]
HIER_DIR = ROOT / "mujic"
CANONICAL_PROTOCOL_REL = "mujic/phase2_protocol.md"
CANONICAL_PROTOCOL = ROOT / CANONICAL_PROTOCOL_REL
CANONICAL_SHA_PATH = HIER_DIR / "phase2_protocol.sha256"
REDIRECT_MARKER = "CANONICAL_REDIRECT"

DATA_ROLE_TRAIN_INTERNAL_DEV = "training_internal_development_split"
DATA_ROLE_DEV_VALIDATION_94 = "development_validation_set_94"
DATA_ROLE_UNTOUCHED_TEST = "untouched_test"

DEV_VALIDATION_CONTAMINATION_NOTE = (
    "The 94-patient set is the development validation set. It has already been "
    "used for model diagnosis, engineering gates, and Phase-2 design; it is NOT "
    "an untouched independent validation set."
)

PHASE2_SEEDS = (42, 3407, 2025)
PHASE2_HEAD_LR_GRID = (1e-4, 3e-4)
PHASE2_FEATURE_LR = 3e-5
PHASE2_FUSION_LR = 0.0
# Locked after internal LR matrix reconcile (offline == ckpt, selected_candidate_only).
PHASE2_SELECTED_HEAD_LR = 3e-4
# Locked after Phase-2 internal LR reconcile (mean(B0,H1), offline≡ckpt).
PHASE2_SELECTED_HEAD_LR = 3e-4

INTERNAL_SPLIT_SEED = 42
INTERNAL_TRAIN_RATIO = 0.8
INTERNAL_SPLIT_LABELS = (0, 1, 2, 3, 4)

PRIMARY_ENDPOINT = "patient_macro_f1"
FIXED_MACRO_F1_LABELS = (0, 1, 2, 3, 4)
SECONDARY_ENDPOINTS = (
    "macro_auc",
    "balanced_accuracy",
    "nll",
    "brier",
    "ece",
)

BOOTSTRAP_N = 10000
BOOTSTRAP_SEED = 20250922
BOOTSTRAP_CI_METHOD = "percentile"
ENGINEERING_TOLERANCE_DELTA = -0.02
STAT_NONINFERIORITY_CI_LOWER_MIN = -0.02
STAT_SUPERIORITY_CI_LOWER_MIN = 0.0

# Back-compat alias name used by older call sites
ENGINEERING_NON_INFERIORITY_DELTA = ENGINEERING_TOLERANCE_DELTA

FORBIDDEN_SUPERIORITY_PHRASES = (
    "显著提升性能",
    "significantly improves performance",
    "显著优于",
    "statistically significantly superior",
)

EXPECTED_RUNS = {
    "internal_lr_matrix_train": 4,
    "frozen_three_seed_train": 6,
    "train_jobs_total": 10,
    "dev_validation_readonly_jobs": 1,
    "untouched_test_readonly_jobs": 1,
    "readonly_eval_jobs_total": 2,
    "jobs_total": 12,  # 10 train + 2 readonly; NOT "12 train + 2 eval"
    "gpu_hours_estimate": 132,
    "keep_frozen_checkpoints": True,
    "best_checkpoint_selection_split": "internal_val",
    "primary_inference_object": "three_seed_probability_ensemble",
    "single_seed_mean_sd_role": "stability_only",
}


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    delta: float
    detail: str


def protocol_sha256(path: Path | None = None) -> str:
    p = path or CANONICAL_PROTOCOL
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_protocol_sha256() -> Path:
    digest = protocol_sha256()
    CANONICAL_SHA_PATH.write_text(digest + "\n", encoding="utf-8")
    return CANONICAL_SHA_PATH


def assert_canonical_protocol() -> Dict[str, Any]:
    if not CANONICAL_PROTOCOL.is_file():
        raise FileNotFoundError(f"canonical protocol missing: {CANONICAL_PROTOCOL}")
    text = CANONICAL_PROTOCOL.read_text(encoding="utf-8")
    if "DRAFT_NOT_EXECUTED" not in text:
        raise AssertionError("canonical protocol must remain DRAFT_NOT_EXECUTED")
    if REDIRECT_MARKER in text:
        raise AssertionError("canonical protocol must not be a redirect stub")
    digest = protocol_sha256()
    recorded = CANONICAL_SHA_PATH.read_text(encoding="utf-8").strip() if CANONICAL_SHA_PATH.exists() else ""
    if recorded and recorded != digest:
        raise AssertionError(
            f"protocol SHA-256 mismatch: file={digest} sidecar={recorded}"
        )
    copies = sorted(HIER_DIR.rglob("phase2_protocol.md"))
    extra: List[str] = []
    for p in copies:
        if p.resolve() == CANONICAL_PROTOCOL.resolve():
            continue
        body = p.read_text(encoding="utf-8")
        if REDIRECT_MARKER in body and CANONICAL_PROTOCOL_REL in body:
            continue
        if hashlib.sha256(p.read_bytes()).hexdigest() == digest:
            extra.append(f"{p} (identical SHA, still discouraged)")
            continue
        raise AssertionError(
            f"divergent phase2_protocol.md copy forbidden: {p}"
        )
    return {
        "canonical": str(CANONICAL_PROTOCOL),
        "sha256": digest,
        "extra_identical": extra,
        "status": "DRAFT_NOT_EXECUTED",
    }


def engineering_tolerance_gate(
    h1_patient_macro_f1: float,
    b0_patient_macro_f1: float,
    *,
    min_delta: float = ENGINEERING_TOLERANCE_DELTA,
) -> GateResult:
    """Point-estimate engineering stop rule. Not statistical non-inferiority."""
    delta = float(h1_patient_macro_f1) - float(b0_patient_macro_f1)
    return GateResult(
        name="engineering_tolerance_gate",
        passed=delta >= min_delta,
        delta=delta,
        detail=f"point_delta={delta:.6f} threshold={min_delta} NOT_statistical_noninferiority",
    )


def engineering_non_inferiority_gate(*args, **kwargs) -> GateResult:
    """Deprecated alias → engineering_tolerance_gate (not a statistical claim)."""
    return engineering_tolerance_gate(*args, **kwargs)


def statistical_noninferiority_gate(
    bootstrap_ci95: Sequence[float],
    *,
    ci_lower_min: float = STAT_NONINFERIORITY_CI_LOWER_MIN,
    point_h1_minus_b0: float | None = None,
) -> GateResult:
    if len(bootstrap_ci95) != 2:
        raise ValueError("bootstrap_ci95 must be [lo, hi]")
    lo, hi = float(bootstrap_ci95[0]), float(bootstrap_ci95[1])
    point = 0.0 if point_h1_minus_b0 is None else float(point_h1_minus_b0)
    return GateResult(
        name="statistical_noninferiority",
        passed=lo > ci_lower_min,
        delta=point,
        detail=f"ci95=[{lo:.6f},{hi:.6f}] require_lower_gt={ci_lower_min}",
    )


def statistical_superiority_gate(
    bootstrap_ci95: Sequence[float],
    *,
    ci_lower_min: float = STAT_SUPERIORITY_CI_LOWER_MIN,
    point_h1_minus_b0: float | None = None,
) -> GateResult:
    if len(bootstrap_ci95) != 2:
        raise ValueError("bootstrap_ci95 must be [lo, hi]")
    lo, hi = float(bootstrap_ci95[0]), float(bootstrap_ci95[1])
    point = 0.0 if point_h1_minus_b0 is None else float(point_h1_minus_b0)
    return GateResult(
        name="statistical_superiority",
        passed=lo > ci_lower_min,
        delta=point,
        detail=f"ci95=[{lo:.6f},{hi:.6f}] require_lower_gt={ci_lower_min}",
    )


def superiority_claim_gate(
    point_h1_minus_b0: float,
    bootstrap_ci95: Sequence[float],
    **_: Any,
) -> GateResult:
    """Deprecated wrapper: statistical_superiority uses CI lower bound only."""
    return statistical_superiority_gate(
        bootstrap_ci95, point_h1_minus_b0=point_h1_minus_b0
    )


def h1_gate_pass(
    h1_patient_macro_f1: float,
    b0_patient_macro_f1: float,
    min_delta: float = -0.02,
) -> bool:
    return engineering_tolerance_gate(
        h1_patient_macro_f1, b0_patient_macro_f1, min_delta=min_delta
    ).passed


def assert_no_superiority_claim_language(text: str, *, superiority_passed: bool) -> None:
    if superiority_passed:
        return
    lowered = text.lower()
    for phrase in FORBIDDEN_SUPERIORITY_PHRASES:
        if phrase.lower() in lowered or phrase in text:
            raise AssertionError(
                f"Forbidden superiority language '{phrase}' without statistical_superiority"
            )


def assert_shared_lr_matrix(
    b0_cfg: Mapping[str, Any],
    h1_cfg: Mapping[str, Any],
    *,
    allowed_head_lrs: Iterable[float] = PHASE2_HEAD_LR_GRID,
) -> Dict[str, Any]:
    keys = ("head_lr", "feature_lr", "fusion_lr")
    for k in keys:
        if float(b0_cfg[k]) != float(h1_cfg[k]):
            raise AssertionError(f"B0/H1 config mismatch on {k}: {b0_cfg[k]} vs {h1_cfg[k]}")
    head = float(b0_cfg["head_lr"])
    if not any(abs(head - float(x)) < 1e-15 for x in allowed_head_lrs):
        raise AssertionError(f"head_lr={head} not in Phase-2 grid {tuple(allowed_head_lrs)}")
    if abs(float(b0_cfg["feature_lr"]) - PHASE2_FEATURE_LR) > 1e-15:
        raise AssertionError(f"feature_lr must be {PHASE2_FEATURE_LR}")
    if abs(float(b0_cfg["fusion_lr"]) - PHASE2_FUSION_LR) > 1e-15:
        raise AssertionError(f"fusion_lr must be {PHASE2_FUSION_LR}")
    return {
        "head_lr": head,
        "feature_lr": PHASE2_FEATURE_LR,
        "fusion_lr": PHASE2_FUSION_LR,
        "shared": True,
    }


def select_shared_head_lr(
    scores: Mapping[float, Mapping[str, float]],
) -> Dict[str, Any]:
    """Pick shared head_lr by mean(B0, H1) internal patient Macro-F1; ties → smaller lr."""
    ranked = []
    for lr, pair in scores.items():
        if "b0" not in pair or "h1" not in pair:
            raise AssertionError("each lr must have both b0 and h1 internal scores")
        score = (float(pair["b0"]) + float(pair["h1"])) / 2.0
        ranked.append((score, -float(lr), float(lr)))  # -lr so smaller lr wins ties
    if not ranked:
        raise AssertionError("empty LR score table")
    ranked.sort(reverse=True)
    best_score, _, best_lr = ranked[0]
    return {
        "head_lr": best_lr,
        "score": best_score,
        "rule": "mean(B0,H1)_then_smaller_lr",
        "per_model_selection_forbidden": True,
    }


def assert_config_frozen_before_dev_validation_reeval(
    *,
    config_frozen: bool,
    allow_dev_validation_eval: bool,
) -> None:
    if allow_dev_validation_eval and not config_frozen:
        raise RuntimeError(
            "Config not frozen: new evaluation on the 94-patient development validation "
            "set is forbidden until the shared Phase-2 config is locked."
        )


def assert_test_set_untouched(*, test_accessed: bool, analysis_frozen: bool) -> None:
    if test_accessed and not analysis_frozen:
        raise RuntimeError(
            "untouched_test may be evaluated only once after config AND analysis code are frozen; "
            "test results must never feed back into model changes."
        )


def _patient_label(rows: Sequence[Mapping[str, Any]]) -> int:
    labels = {int(r["label"]) for r in rows}
    if len(labels) != 1:
        raise AssertionError(f"patient has conflicting 5-class labels: {labels}")
    lab = next(iter(labels))
    if lab not in INTERNAL_SPLIT_LABELS:
        raise AssertionError(f"label {lab} not in {INTERNAL_SPLIT_LABELS}")
    return lab


def make_internal_development_split(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = INTERNAL_SPLIT_SEED,
    train_ratio: float = INTERNAL_TRAIN_RATIO,
) -> Dict[str, Any]:
    """Patient-level stratified split. records: {patient_id, label} (one or many slices)."""
    by_pid: Dict[str, List[Mapping[str, Any]]] = {}
    for rec in records:
        pid = str(rec["patient_id"])
        by_pid.setdefault(pid, []).append(rec)
    patients = []
    for pid, rows in by_pid.items():
        patients.append({"patient_id": pid, "label": _patient_label(rows), "n_slices": len(rows)})
    rng = np.random.default_rng(seed)
    buckets: Dict[int, List[Dict[str, Any]]] = {c: [] for c in INTERNAL_SPLIT_LABELS}
    for p in patients:
        buckets[int(p["label"])].append(p)
    train_ids: List[str] = []
    val_ids: List[str] = []
    for c in INTERNAL_SPLIT_LABELS:
        group = list(buckets[c])
        rng.shuffle(group)
        n_train = int(round(len(group) * train_ratio))
        if group and n_train == 0:
            n_train = 1
        if group and n_train == len(group) and len(group) > 1:
            n_train = len(group) - 1
        train_ids.extend(p["patient_id"] for p in group[:n_train])
        val_ids.extend(p["patient_id"] for p in group[n_train:])
    train_set, val_set = set(train_ids), set(val_ids)
    if train_set & val_set:
        raise AssertionError("patient leaked across internal train/val")
    role = {pid: "train_fit" for pid in train_ids}
    role.update({pid: "internal_val" for pid in val_ids})
    lines = []
    for p in sorted(patients, key=lambda x: x["patient_id"]):
        lines.append(f"{p['patient_id']}\t{role[p['patient_id']]}\t{p['label']}")
    split_hash = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return {
        "seed": seed,
        "train_ratio": train_ratio,
        "unit": "patient",
        "stratify": "five_class_label",
        "train_fit_patient_ids": sorted(train_ids),
        "internal_val_patient_ids": sorted(val_ids),
        "n_train_fit": len(train_ids),
        "n_internal_val": len(val_ids),
        "split_hash": split_hash,
        "manifest_lines": lines,
    }


def average_seed_patient_probs(seed_probs: Sequence[np.ndarray]) -> np.ndarray:
    arrs = [np.asarray(p, dtype=np.float64) for p in seed_probs]
    if len(arrs) != len(PHASE2_SEEDS):
        raise AssertionError(f"expected {len(PHASE2_SEEDS)} seed probability arrays")
    shape = arrs[0].shape
    if any(a.shape != shape for a in arrs):
        raise AssertionError("seed probability arrays must share shape [n_patients, 5]")
    if shape[-1] != 5:
        raise AssertionError("probabilities must be 5-class")
    return np.mean(np.stack(arrs, axis=0), axis=0)


def _macro_f1_fixed_labels(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return patient_macro_f1(y_true.tolist(), y_pred.tolist(), num_classes=5)


def paired_bootstrap_delta_macro_f1(
    y_true: Sequence[int],
    pred_b0: Sequence[int] | None = None,
    pred_h1: Sequence[int] | None = None,
    *,
    probs_b0: np.ndarray | None = None,
    probs_h1: np.ndarray | None = None,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
    ci_method: str = BOOTSTRAP_CI_METHOD,
) -> Dict[str, Any]:
    """Patient-level paired percentile bootstrap of ΔMacro-F1 (H1−B0)."""
    if ci_method != "percentile":
        raise ValueError("Phase-2 CI is locked to percentile (BCa is not used)")
    y = np.asarray(y_true, dtype=np.int64)
    if probs_b0 is not None and probs_h1 is not None:
        pb = np.asarray(probs_b0)
        ph = np.asarray(probs_h1)
        if pb.shape != ph.shape or pb.shape[0] != len(y) or pb.shape[1] != 5:
            raise AssertionError("paired probs must be [n,5] aligned to y_true")
        pred_b = pb.argmax(axis=1)
        pred_h = ph.argmax(axis=1)
    else:
        pred_b = np.asarray(pred_b0, dtype=np.int64)
        pred_h = np.asarray(pred_h1, dtype=np.int64)
        if pred_b.shape != pred_h.shape or pred_b.shape[0] != len(y):
            raise AssertionError("paired preds must align to y_true")
    n = len(y)
    point = _macro_f1_fixed_labels(y, pred_h) - _macro_f1_fixed_labels(y, pred_b)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        # Same patient index for B0 and H1; missing class keeps labels=[0..4]
        deltas[i] = _macro_f1_fixed_labels(y[idx], pred_h[idx]) - _macro_f1_fixed_labels(
            y[idx], pred_b[idx]
        )
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {
        "n_patients": int(n),
        "n_bootstrap": n_boot,
        "seed": seed,
        "ci_method": "percentile",
        "labels": list(FIXED_MACRO_F1_LABELS),
        "point_h1_minus_b0_macro_f1": float(point),
        "ci95": [float(lo), float(hi)],
        "statistical_noninferiority": bool(float(lo) > STAT_NONINFERIORITY_CI_LOWER_MIN),
        "statistical_superiority": bool(float(lo) > STAT_SUPERIORITY_CI_LOWER_MIN),
        "scope": "pre_registered_not_for_automatic_paper_claim",
    }


def phase2_status() -> Dict[str, Any]:
    sha = protocol_sha256() if CANONICAL_PROTOCOL.exists() else None
    return {
        "status": "DRAFT_NOT_EXECUTED",
        "canonical_protocol": CANONICAL_PROTOCOL_REL,
        "protocol_sha256": sha,
        "seeds_reserved": list(PHASE2_SEEDS),
        "seed_selection": "all_three_no_best_seed",
        "primary_inference_object": "three_seed_probability_ensemble",
        "single_seed_mean_sd_role": "stability_only",
        "best_checkpoint_selection_split": "internal_val",
        "primary_endpoint": PRIMARY_ENDPOINT,
        "secondary_endpoints": list(SECONDARY_ENDPOINTS),
        "data_roles": {
            "tune": DATA_ROLE_TRAIN_INTERNAL_DEV,
            "dev_compare": DATA_ROLE_DEV_VALIDATION_94,
            "final_once": DATA_ROLE_UNTOUCHED_TEST,
        },
        "internal_split": {
            "unit": "patient",
            "stratify": "five_class_label",
            "seed": INTERNAL_SPLIT_SEED,
            "train_ratio": INTERNAL_TRAIN_RATIO,
        },
        "gates": (
            "engineering_tolerance_gate",
            "statistical_noninferiority",
            "statistical_superiority",
        ),
        "bootstrap": {
            "n": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
            "method": BOOTSTRAP_CI_METHOD,
            "paired": True,
            "labels": list(FIXED_MACRO_F1_LABELS),
        },
        "expected_runs": EXPECTED_RUNS,
        "dev_validation_note": DEV_VALIDATION_CONTAMINATION_NOTE,
        "training_started": False,
        "test_set_accessed": False,
    }
