"""Single shared joint-leaf evaluation path for train / eval.py / offline diagnose.

Predictions:
  B0: softmax(raw logits)
  H1: packed['p_leaf']
Labels / positive_mask / root targets / (target-1) are NEVER used for prediction.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

from .constants import ARCH_VERSION, LABEL_ORDER, POSITIVE_JOINT_ORDER
from .decode import patient_macro_f1

logger = logging.getLogger(__name__)

EXPECTED_VAL = {
    "n_slices": 473,
    "n_patients": 94,
    "patient_class_counts": {0: 31, 1: 21, 2: 28, 3: 9, 4: 5},
    "positive_slice_counts": {1: 119, 2: 158, 3: 32, 4: 29},
    "positive_patient_counts": {1: 21, 2: 28, 3: 9, 4: 5},
}

CLASS_NAMES = list(LABEL_ORDER)
PROB_ATOL = 1e-5
DEDUP_PROB_ATOL = 1e-6


def split_file_hash(split_csv: Path) -> str:
    data = Path(split_csv).read_bytes()
    return hashlib.sha256(data).hexdigest()


def dataset_split_hash(split_dir: Path) -> str:
    """Hash of train+val CSVs (order-independent concatenation of file hashes)."""
    parts = []
    for name in ("train.csv", "val.csv"):
        p = Path(split_dir) / name
        if not p.exists():
            raise FileNotFoundError(p)
        parts.append(f"{name}:{split_file_hash(p)}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def assert_prediction_source_contract(kind: str, packed: Mapping[str, Any]) -> None:
    """Runtime + unit-testable: labels must not appear in prediction tensors."""
    forbidden_in_pred = (
        "target",
        "positive_mask",
        "y",
        "labels",
        "label",
        "target_minus_one",
        "true_root",
        "root_target",
    )
    for key in forbidden_in_pred:
        if key in packed:
            raise AssertionError(f"prediction pack must not contain label-derived key {key!r}")
    if kind == "b0":
        if "logits" not in packed:
            raise AssertionError("B0 prediction requires packed['logits']")
    elif kind == "h1":
        if "p_leaf" not in packed:
            raise AssertionError("H1 prediction requires packed['p_leaf']")
        if "log_p_leaf" not in packed:
            raise AssertionError("H1 pack missing log_p_leaf")
        if hasattr(packed, "final_classifier"):
            raise AssertionError("final_classifier bypass forbidden")
        p = packed["p_leaf"]
        pred = packed["p_leaf"].argmax(dim=-1)
        if "pred" in packed and not torch.equal(pred, packed["pred"]):
            raise AssertionError("pred must equal argmax(p_leaf)")
        if not torch.allclose(p.sum(-1), torch.ones(p.size(0), device=p.device), atol=PROB_ATOL):
            raise AssertionError("p_leaf must sum to 1")
    else:
        raise ValueError(kind)


def extract_joint_probs(
    kind: str,
    *,
    returned_logits: torch.Tensor,
    packed: Mapping[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Return (p_leaf [N,5], slice_pred [N], extras). Never uses labels."""
    assert_prediction_source_contract(kind, packed)
    if kind == "b0":
        logits = packed.get("logits", returned_logits)
        if "logits" in packed and not torch.allclose(logits, returned_logits, atol=1e-5, rtol=1e-5):
            raise AssertionError("B0 returned logits != packed['logits']")
        probs_try = logits.exp()
        if bool((logits <= 0).all().item()) and torch.allclose(
            probs_try.sum(-1), torch.ones(logits.size(0), device=logits.device), atol=1e-3
        ):
            raise AssertionError("B0 extract_joint_probs received log-probabilities; need raw logits")
        p = F.softmax(logits, dim=-1)
        pred = p.argmax(dim=-1)
        extras = {
            "root_probability": (1.0 - p[:, 0]),
            "positive_probs": p[:, 1:],
        }
        return p, pred, extras

    if kind != "h1":
        raise ValueError(kind)
    p = packed["p_leaf"]
    if returned_logits is not None:
        if not torch.allclose(returned_logits.exp(), p, atol=1e-4, rtol=1e-4):
            raise AssertionError("H1 returned log_p.exp() != packed['p_leaf']")
    pred = p.argmax(dim=-1)
    root_logit = packed["root_logit"].reshape(-1)
    root_prob = torch.sigmoid(root_logit)
    pos_probs = packed.get("p_cond")
    if pos_probs is None:
        pos_probs = F.softmax(packed["positive_logits"], dim=-1)
    extras = {
        "root_probability": root_prob,
        "positive_probs": pos_probs,
        "root_logit": root_logit,
        "positive_logits": packed["positive_logits"],
    }
    return p, pred, extras


def _as_list(raw, n: int) -> List[str]:
    if raw is None:
        return [f"missing_{i}" for i in range(n)]
    if torch.is_tensor(raw):
        return [str(x) for x in raw.detach().cpu().tolist()]
    if isinstance(raw, (list, tuple, np.ndarray)):
        out = [str(x) for x in raw]
        if len(out) != n:
            raise AssertionError(f"id list length {len(out)} != batch {n}")
        return out
    return [str(raw)] * n


def dedupe_by_sample_id(
    sample_ids: Sequence[int],
    patient_ids: Sequence[str],
    labels: Sequence[int],
    probs: np.ndarray,
    extras: Optional[Dict[str, np.ndarray]] = None,
    atol: float = DEDUP_PROB_ATOL,
) -> Dict[str, Any]:
    """Keep first occurrence of each sample_id. Fail if duplicate rows disagree."""
    probs = np.asarray(probs, dtype=np.float64)
    seen: Dict[int, int] = {}
    keep: List[int] = []
    for i, sid in enumerate(sample_ids):
        sid = int(sid)
        if sid not in seen:
            seen[sid] = i
            keep.append(i)
            continue
        j = seen[sid]
        if str(patient_ids[i]) != str(patient_ids[j]):
            raise AssertionError(
                f"DDP duplicate sample_id={sid} has conflicting patient_id "
                f"{patient_ids[j]!r} vs {patient_ids[i]!r}"
            )
        if int(labels[i]) != int(labels[j]):
            raise AssertionError(
                f"DDP duplicate sample_id={sid} has conflicting labels "
                f"{labels[j]} vs {labels[i]}"
            )
        if not np.allclose(probs[i], probs[j], atol=atol, rtol=0):
            max_diff = float(np.max(np.abs(probs[i] - probs[j])))
            raise AssertionError(
                f"DDP duplicate sample_id={sid} has conflicting probs "
                f"(max_abs_diff={max_diff}); refusing to silently keep one row"
            )
        if extras:
            for key, arr in extras.items():
                a = np.asarray(arr)
                if a.ndim == 1:
                    if not np.allclose(a[i], a[j], atol=atol, rtol=0):
                        raise AssertionError(f"DDP duplicate sample_id={sid} conflict on {key}")
                else:
                    if not np.allclose(a[i], a[j], atol=atol, rtol=0):
                        raise AssertionError(f"DDP duplicate sample_id={sid} conflict on {key}")
    keep_i = np.asarray(keep, dtype=np.int64)
    out = {
        "sample_ids": [int(sample_ids[i]) for i in keep_i],
        "patient_ids": [str(patient_ids[i]) for i in keep_i],
        "labels": np.asarray(labels, dtype=np.int64)[keep_i],
        "probs": probs[keep_i],
        "n_dropped_duplicates": int(len(sample_ids) - len(keep_i)),
    }
    if extras:
        out["extras"] = {}
        for key, arr in extras.items():
            a = np.asarray(arr)
            out["extras"][key] = a[keep_i]
    return out


def assert_expected_val_counts(
    labels: np.ndarray,
    patient_ids: Sequence[str],
    *,
    split_hash: str,
    expected_split_hash: Optional[str] = None,
    expected: Mapping[str, Any] = EXPECTED_VAL,
) -> Dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    n_slices = int(len(labels))
    # patient label = first slice label
    buckets: Dict[str, List[int]] = defaultdict(list)
    order: List[str] = []
    for i, pid in enumerate(patient_ids):
        if pid not in buckets:
            order.append(pid)
        buckets[pid].append(i)
    patient_labels = [int(labels[buckets[p][0]]) for p in order]
    n_patients = len(order)
    pc = Counter(patient_labels)
    sc = Counter(int(x) for x in labels.tolist())
    pos_sc = {k: sc.get(k, 0) for k in (1, 2, 3, 4)}
    pos_pc = {k: pc.get(k, 0) for k in (1, 2, 3, 4)}

    errors = []
    if n_slices != expected["n_slices"]:
        errors.append(f"n_slices {n_slices} != {expected['n_slices']}")
    if n_patients != expected["n_patients"]:
        errors.append(f"n_patients {n_patients} != {expected['n_patients']}")
    for k, v in expected["patient_class_counts"].items():
        if pc.get(k, 0) != v:
            errors.append(f"patient class {k} count {pc.get(k, 0)} != {v}")
    for k, v in expected["positive_slice_counts"].items():
        if pos_sc.get(k, 0) != v:
            errors.append(f"positive slice class {k} count {pos_sc.get(k, 0)} != {v}")
    for k, v in expected["positive_patient_counts"].items():
        if pos_pc.get(k, 0) != v:
            errors.append(f"positive patient class {k} count {pos_pc.get(k, 0)} != {v}")
    if expected_split_hash is not None and split_hash != expected_split_hash:
        errors.append(f"dataset_split_hash mismatch {split_hash} != {expected_split_hash}")
    if errors:
        raise AssertionError("val set fingerprint failed:\n  - " + "\n  - ".join(errors))
    return {
        "n_slices": n_slices,
        "n_patients": n_patients,
        "patient_class_counts": {str(k): pc.get(k, 0) for k in range(5)},
        "positive_slice_counts": {str(k): pos_sc[k] for k in (1, 2, 3, 4)},
        "positive_patient_counts": {str(k): pos_pc[k] for k in (1, 2, 3, 4)},
        "dataset_split_hash": split_hash,
    }


def patient_aggregate(probs: np.ndarray, labels: np.ndarray, patient_ids: Sequence[str]) -> Dict[str, Any]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    order: List[str] = []
    for i, pid in enumerate(patient_ids):
        if pid not in buckets:
            order.append(pid)
        buckets[pid].append(i)
    y_true, y_pred, mean_probs = [], [], []
    for pid in order:
        idx = buckets[pid]
        mean_p = probs[idx].mean(axis=0)
        mean_probs.append(mean_p)
        y_pred.append(int(mean_p.argmax()))
        y_true.append(int(labels[idx[0]]))
    y_true_a = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred)
    mean_probs_a = np.stack(mean_probs, 0)
    out = {
        "patient_ids": order,
        "y_true": y_true_a,
        "y_pred": y_pred_a,
        "mean_probs": mean_probs_a,
        "patient_macro_f1": float(patient_macro_f1(y_true_a, y_pred_a)),
        "patient_accuracy": float(accuracy_score(y_true_a, y_pred_a)),
        "pred_counts": {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(y_pred_a.tolist()).items())},
        "true_counts": {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(y_true_a.tolist()).items())},
        "n_patients": float(len(order)),
    }
    try:
        y_bin = label_binarize(y_true_a, classes=list(range(5)))
        out["patient_auc"] = float(roc_auc_score(y_bin, mean_probs_a, multi_class="ovr", average="macro"))
    except ValueError:
        out["patient_auc"] = float("nan")
    return out


def _forward_batch(model, batch, device):
    ct = batch["ct_image"].to(device, non_blocking=True)
    mask = batch["mask_image"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True).long()
    if "input_ids" in batch:
        text = (batch["input_ids"].to(device), batch["attention_mask"].to(device))
    elif "text_input_ids" in batch:
        text = (batch["text_input_ids"].to(device), batch["text_attention_mask"].to(device))
    else:
        text = None
    clin = batch.get("clinical_features")
    if clin is not None:
        clin = clin.to(device, non_blocking=True)
    path = batch.get("pathology_image")
    if path is not None:
        path = path.to(device, non_blocking=True)
    hp = batch.get("has_pathology")
    if hp is not None and not isinstance(hp, torch.Tensor):
        hp = torch.tensor([bool(x) for x in hp], device=device)
    elif isinstance(hp, torch.Tensor):
        hp = hp.to(device, non_blocking=True)
    n_sl = batch.get("pathology_n_slides")
    if isinstance(n_sl, torch.Tensor):
        n_sl = n_sl.to(device, non_blocking=True)
    out = model(
        ct_images=ct,
        mask_images=mask,
        pathology_images=path,
        text_inputs=text,
        clinical_features=clin,
        knowledge_features=None,
        has_pathology=hp,
        pathology_n_slides=n_sl,
    )
    logits = out[0] if isinstance(out, tuple) else out
    clf = model.module.classifier if hasattr(model, "module") else model.classifier
    packed = getattr(clf, "_last_hierarchical_outputs", None)
    if not packed:
        raise RuntimeError("classifier missing _last_hierarchical_outputs after forward")
    return logits, packed, labels


def evaluate_joint_leaf(
    model,
    dataloader,
    device,
    *,
    kind: str,
    split_hash: str,
    expected_split_hash: Optional[str] = None,
    enforce_expected_counts: bool = True,
    distributed_gather: bool = True,
) -> Dict[str, Any]:
    """Canonical evaluation. Call from Trainer / eval.py / offline scripts only."""
    if kind not in {"b0", "h1"}:
        raise ValueError(kind)
    model.eval()
    rows = {
        "sample_ids": [],
        "patient_ids": [],
        "labels": [],
        "probs": [],
        "preds": [],
        "root_probability": [],
        "positive_probs": [],
    }
    loss_sum = 0.0
    sample_count = 0

    with torch.inference_mode():
        for batch in dataloader:
            logits, packed, labels = _forward_batch(model, batch, device)
            # labels only for loss / metrics below — not passed into extract
            p, pred, extras = extract_joint_probs(kind, returned_logits=logits, packed=packed)

            n = int(labels.numel())
            # Loss (labels allowed here)
            clf = model.module.classifier if hasattr(model, "module") else model.classifier
            if hasattr(clf, "compute_hierarchical_loss"):
                # re-attach packed for loss helper
                clf._last_hierarchical_outputs = packed
                loss, _ = clf.compute_hierarchical_loss(labels)
            else:
                loss = F.nll_loss(p.clamp_min(1e-12).log(), labels) if kind == "h1" else F.cross_entropy(logits, labels)
            loss_sum += float(loss.item()) * n
            sample_count += n

            sids = batch.get("sample_id")
            if sids is None:
                raise AssertionError("batch missing sample_id — required for DDP dedupe")
            if torch.is_tensor(sids):
                sid_list = [int(x) for x in sids.detach().cpu().tolist()]
            else:
                sid_list = [int(x) for x in sids]
            pids = _as_list(batch.get("patient_id"), n)
            rows["sample_ids"].extend(sid_list)
            rows["patient_ids"].extend(pids)
            rows["labels"].extend(labels.detach().cpu().tolist())
            rows["probs"].append(p.detach().float().cpu())
            rows["preds"].extend(pred.detach().cpu().tolist())
            rows["root_probability"].append(extras["root_probability"].detach().float().cpu().reshape(-1))
            rows["positive_probs"].append(extras["positive_probs"].detach().float().cpu())

    probs = torch.cat(rows["probs"], dim=0).numpy()
    root_p = torch.cat(rows["root_probability"], dim=0).numpy()
    pos_p = torch.cat(rows["positive_probs"], dim=0).numpy()
    labels_a = np.asarray(rows["labels"], dtype=np.int64)
    preds_a = np.asarray(rows["preds"], dtype=np.int64)

    if distributed_gather:
        from .train_diag import all_gather_rows, reduce_mean_loss

        gathered = all_gather_rows(
            rows["sample_ids"],
            rows["patient_ids"],
            labels_a.tolist(),
            torch.as_tensor(probs),
            extras={
                "preds": torch.as_tensor(preds_a),
                "root_probability": torch.as_tensor(root_p),
                "positive_probs": torch.as_tensor(pos_p),
            },
        )
        avg_loss = reduce_mean_loss(loss_sum, sample_count, device=device)
        sample_ids = gathered["sample_ids"]
        patient_ids = gathered["patient_ids"]
        labels_a = np.asarray(gathered["labels"], dtype=np.int64)
        probs = (
            gathered["probs"].numpy()
            if torch.is_tensor(gathered["probs"])
            else np.asarray(gathered["probs"])
        )
        preds_a = (
            gathered["preds"].numpy().astype(np.int64)
            if torch.is_tensor(gathered["preds"])
            else np.asarray(gathered["preds"], dtype=np.int64)
        )
        root_p = (
            gathered["root_probability"].numpy().reshape(-1)
            if torch.is_tensor(gathered["root_probability"])
            else np.asarray(gathered["root_probability"]).reshape(-1)
        )
        pos_p = (
            gathered["positive_probs"].numpy()
            if torch.is_tensor(gathered["positive_probs"])
            else np.asarray(gathered["positive_probs"])
        )
    else:
        from .train_diag import reduce_mean_loss

        avg_loss = reduce_mean_loss(loss_sum, sample_count, device=device)
        sample_ids = rows["sample_ids"]
        patient_ids = rows["patient_ids"]

    deduped = dedupe_by_sample_id(
        sample_ids,
        patient_ids,
        labels_a.tolist(),
        probs,
        extras={"preds": preds_a, "root_probability": root_p, "positive_probs": pos_p},
    )
    labels_a = deduped["labels"]
    patient_ids = deduped["patient_ids"]
    sample_ids = deduped["sample_ids"]
    probs = deduped["probs"]
    preds_a = deduped["extras"]["preds"]
    root_p = deduped["extras"]["root_probability"]
    pos_p = deduped["extras"]["positive_probs"]

    fingerprint = None
    if enforce_expected_counts:
        fingerprint = assert_expected_val_counts(
            labels_a,
            patient_ids,
            split_hash=split_hash,
            expected_split_hash=expected_split_hash,
        )
    else:
        fingerprint = {
            "n_slices": int(len(labels_a)),
            "n_patients": int(len(set(patient_ids))),
            "dataset_split_hash": split_hash,
        }

    patient = patient_aggregate(probs, labels_a, patient_ids)
    slice_macro = float(f1_score(labels_a, preds_a, average="macro", labels=list(range(5)), zero_division=0))
    slice_acc = float(accuracy_score(labels_a, preds_a))

    slice_frame = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "patient_id": patient_ids,
            "true_label": labels_a.tolist(),
            "slice_pred": preds_a.tolist(),
            "prob_0": probs[:, 0],
            "prob_1": probs[:, 1],
            "prob_2": probs[:, 2],
            "prob_3": probs[:, 3],
            "prob_4": probs[:, 4],
            "root_probability": root_p,
            "pos_prob_EGFR19": pos_p[:, 0],
            "pos_prob_EGFR21": pos_p[:, 1],
            "pos_prob_EGFR19_TP53": pos_p[:, 2],
            "pos_prob_EGFR21_TP53": pos_p[:, 3],
        }
    ).sort_values("sample_id").reset_index(drop=True)

    metrics = {
        "val_loss": float(avg_loss),
        "slice_macro_f1": slice_macro,
        "slice_accuracy": slice_acc,
        "patient_macro_f1": patient["patient_macro_f1"],
        "patient_accuracy": patient["patient_accuracy"],
        "patient_auc": patient["patient_auc"],
        "n_patients": patient["n_patients"],
        "pred_class_counts": {str(c): int((preds_a == c).sum()) for c in range(5)},
        "true_class_counts": {str(c): int((labels_a == c).sum()) for c in range(5)},
        "patient_pred_counts": patient["pred_counts"],
        "patient_true_counts": patient["true_counts"],
        "fingerprint": fingerprint,
        "kind": kind,
        "predict_source": "softmax(logits)" if kind == "b0" else "p_leaf",
        "n_dropped_duplicates": deduped["n_dropped_duplicates"],
    }
    return {
        "metrics": metrics,
        "slice_frame": slice_frame,
        "patient": patient,
    }


def compare_slice_frames(a: pd.DataFrame, b: pd.DataFrame, atol: float = 1e-5) -> Dict[str, Any]:
    """Row-wise compare by sample_id."""
    aa = a.sort_values("sample_id").reset_index(drop=True)
    bb = b.sort_values("sample_id").reset_index(drop=True)
    if len(aa) != len(bb):
        raise AssertionError(f"slice count mismatch {len(aa)} vs {len(bb)}")
    if not np.array_equal(aa["sample_id"].values, bb["sample_id"].values):
        raise AssertionError("sample_id sets differ")
    if not np.array_equal(aa["true_label"].values, bb["true_label"].values):
        raise AssertionError("true_label mismatch between runs")
    if list(aa["patient_id"]) != list(bb["patient_id"]):
        raise AssertionError("patient_id mismatch between runs")
    prob_cols = [f"prob_{i}" for i in range(5)]
    diff = (aa[prob_cols].values - bb[prob_cols].values)
    max_abs = float(np.max(np.abs(diff)))
    pred_mismatch = int((aa["slice_pred"].values != bb["slice_pred"].values).sum())
    return {
        "n": int(len(aa)),
        "max_abs_prob_diff": max_abs,
        "mean_abs_prob_diff": float(np.mean(np.abs(diff))),
        "slice_pred_mismatches": pred_mismatch,
        "probs_allclose": bool(max_abs <= atol),
    }
