#!/usr/bin/env python3
"""Phase-2 three-seed matrix: B0/H1 × {42,3407,2025} at locked head_lr=3e-4.

Requires config_freeze_audit.audit_passed=True.
After EACH run: offline re-eval with experimental_modules contract
(pass1==pass2, F1 vs ckpt ≤1e-6). Stop on first failure.
Does NOT touch 94/test/H2–H6.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, recall_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mujic.run_phase2_internal_lr import (  # noqa: E402
    BATCH_SIZE,
    MAX_EPOCHS,
    N_GPUS,
    evaluate_best_on_internal_val,
)
from mujic.checkpoint import (  # noqa: E402
    LOADER_VERSION,
    config_hash,
)
from mujic.constants import (  # noqa: E402
    HEAD_BY_KIND,
    LABEL_ORDER,
)
from mujic.phase2_protocol_checks import (  # noqa: E402
    PHASE2_FEATURE_LR,
    PHASE2_FUSION_LR,
    PHASE2_SEEDS,
    PHASE2_SELECTED_HEAD_LR,
    assert_canonical_protocol,
)

LR_OUT = ROOT / "mujic/gate_runs/phase2_internal_lr"
AUDIT_JSON = LR_OUT / "config_freeze_audit" / "config_freeze_audit.json"
OUT = ROOT / "mujic/gate_runs/phase2_three_seed"
SPLIT_DIR = LR_OUT / "internal_split_dir"
SPLIT_META = LR_OUT / "internal_split_meta.json"
F1_TOL = 1e-6
KINDS = ("b0", "h1")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_freeze_audit() -> Dict[str, Any]:
    if not AUDIT_JSON.exists():
        raise RuntimeError(f"freeze audit missing: {AUDIT_JSON}")
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    if not audit.get("audit_passed"):
        raise RuntimeError(f"freeze audit not passed: {audit.get('failures')}")
    locked = audit.get("locked") or {}
    if abs(float(locked.get("selected_head_lr", -1)) - PHASE2_SELECTED_HEAD_LR) > 1e-15:
        raise RuntimeError("freeze audit head_lr mismatch")
    return audit


def patient_frame_from_offline(off: Dict[str, Any]) -> pd.DataFrame:
    frame = off.get("slice_frame")
    if frame is None or len(frame) == 0:
        raise RuntimeError("offline result missing slice_frame")
    rows = []
    for pid, sub in frame.groupby("patient_id", sort=False):
        probs = sub[[f"prob_{i}" for i in range(5)]].mean().values
        y = int(sub["true_label"].iloc[0])
        pred = int(probs.argmax())
        rows.append(
            {
                "patient_id": str(pid),
                "true_label": y,
                "pred_label": pred,
                **{f"prob_{i}": float(probs[i]) for i in range(5)},
            }
        )
    return pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)


def offline_gate(kind: str, ckpt: Path, run_out: Path) -> Dict[str, Any]:
    print(f"==== OFFLINE GATE {ckpt.parent.parent.name} pass1 ====", flush=True)
    off1 = evaluate_best_on_internal_val(kind, ckpt, SPLIT_DIR, device="cuda:0")
    print(f"==== OFFLINE GATE {ckpt.parent.parent.name} pass2 ====", flush=True)
    off2 = evaluate_best_on_internal_val(kind, ckpt, SPLIT_DIR, device="cuda:0")
    pf1 = patient_frame_from_offline(off1)
    pf2 = patient_frame_from_offline(off2)
    if list(pf1["patient_id"]) != list(pf2["patient_id"]):
        raise AssertionError("patient_id mismatch pass1/pass2")
    if not np.array_equal(pf1["pred_label"].values, pf2["pred_label"].values):
        raise AssertionError("pred_label mismatch pass1/pass2")
    probs_a = pf1[[f"prob_{i}" for i in range(5)]].values
    probs_b = pf2[[f"prob_{i}" for i in range(5)]].values
    max_abs = float(np.max(np.abs(probs_a - probs_b)))
    if max_abs > 0.0:
        raise AssertionError(f"prob max_abs={max_abs} > 0")

    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not blob.get("experimental_modules_only"):
        raise RuntimeError("checkpoint missing experimental_modules_only=True")
    if "experimental_state_dict" not in blob:
        raise RuntimeError("checkpoint missing experimental_state_dict")
    if not blob.get("base_weight_shas"):
        raise RuntimeError("checkpoint missing base_weight_shas")

    stored_f1 = float((blob.get("metrics") or {}).get("patient_macro_f1"))
    offline_f1 = float(off1["internal_val_patient_macro_f1"])
    if abs(offline_f1 - stored_f1) > F1_TOL:
        raise AssertionError(f"offline F1 {offline_f1} vs ckpt {stored_f1}")

    load_report = off1.get("load_report") or {}
    cov = load_report.get("coverage") or {}
    if cov.get("head_tensor_ratio") != 1.0:
        raise RuntimeError("head coverage != 100%")
    if cov.get("experimental_module_tensor_ratio") != 1.0:
        raise RuntimeError("experimental module coverage != 100%")

    y = pf1["true_label"].to_numpy()
    p = pf1["pred_label"].to_numpy()
    cm = confusion_matrix(y, p, labels=[0, 1, 2, 3, 4]).tolist()
    recalls = recall_score(y, p, labels=[0, 1, 2, 3, 4], average=None, zero_division=0)
    recall_map = {LABEL_ORDER[i]: float(recalls[i]) for i in range(5)}
    pred_counts = {LABEL_ORDER[i]: int((p == i).sum()) for i in range(5)}
    true_counts = {LABEL_ORDER[i]: int((y == i).sum()) for i in range(5)}

    run_out.mkdir(parents=True, exist_ok=True)
    pf1.to_csv(run_out / "patient_predictions.csv", index=False)
    gate = {
        "passed": True,
        "offline_f1": offline_f1,
        "ckpt_stored_f1": stored_f1,
        "delta_vs_ckpt": abs(offline_f1 - stored_f1),
        "pass1_pass2_max_abs_prob": max_abs,
        "n_patients": int(len(pf1)),
        "confusion_matrix": cm,
        "per_class_recall": recall_map,
        "patient_pred_counts": pred_counts,
        "patient_true_counts": true_counts,
        "checkpoint_sha256": _sha256_file(ckpt),
        "load_coverage": cov,
        "loader_version": load_report.get("loader_version") or LOADER_VERSION,
        "experimental_modules_only": True,
        "save_contract": blob.get("save_contract"),
        "n_experimental_params": blob.get("n_experimental_params"),
        "base_weight_shas_present": True,
    }
    (run_out / "offline_gate.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return gate


def launch_one(kind: str, seed: int, split_meta: Dict[str, Any], protocol_sha: str) -> Dict[str, Any]:
    head_lr = PHASE2_SELECTED_HEAD_LR
    run_id = f"p2_{kind}_hlr3e-4_seed{seed}"
    cfg = {
        "run_id": run_id,
        "phase": "phase2_three_seed_matrix",
        "status": "RUNNING",
        "protocol_sha256": protocol_sha,
        "head_type": HEAD_BY_KIND[kind],
        "joint_leaf": kind,
        "head_lr": head_lr,
        "feature_lr": PHASE2_FEATURE_LR,
        "fusion_lr": PHASE2_FUSION_LR,
        "seed": seed,
        "paired_shared_init_seed": seed,
        "split_hash": split_meta["split_hash"],
        "split_dir": split_meta["split_dir"],
        "expected_val_patients": split_meta["n_internal_val"],
        "max_epochs": MAX_EPOCHS,
        "batch_size_per_gpu": BATCH_SIZE,
        "n_gpus": N_GPUS,
        "selection_metric": "internal_val_patient_macro_f1",
        "save_contract": "experimental_modules_v1",
        "forbidden": ["development_validation_set_94", "untouched_test", "H2-H6"],
    }
    cfg["config_hash"] = config_hash(cfg)
    cfg_path = OUT / "configs" / f"{run_id}.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "HIKNOW_PHASE2_SEED_MATRIX": "1",
            "HIKNOW_PHASE2_INTERNAL_LR": "1",  # reuse freeze/LR wiring
            "HIKNOW_HEAD_LR": str(head_lr),
            "HIKNOW_FEATURE_LR": str(PHASE2_FEATURE_LR),
            "HIKNOW_FUSION_LR": str(PHASE2_FUSION_LR),
            "HIKNOW_EXPECTED_VAL_PATIENTS": str(split_meta["n_internal_val"]),
            "HIKNOW_SPLIT_DIR": split_meta["split_dir"],
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        }
    )
    log_path = OUT / "logs" / f"{run_id}.train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "torchrun",
        f"--nproc_per_node={N_GPUS}",
        "train.py",
        "--stage",
        "sft",
        "--epochs",
        str(MAX_EPOCHS),
        "--batch_size",
        str(BATCH_SIZE),
        "--seed",
        str(seed),
        "--run_name",
        run_id,
        "--model_save_dir",
        str(OUT / "models"),
        "--log_dir",
        str(OUT / "train_logs"),
        "--split_dir",
        split_meta["split_dir"],
        "--joint_leaf",
        kind,
    ]
    t0 = time.time()
    status = "ok"
    failure_reason = ""
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if proc.returncode != 0:
            status = "failed"
            failure_reason = f"torchrun exit={proc.returncode}; see {log_path}"
    except Exception as exc:  # noqa: BLE001
        status = "failed"
        failure_reason = repr(exc)
        with log_path.open("a", encoding="utf-8") as logf:
            logf.write("\n" + traceback.format_exc())
    elapsed = time.time() - t0
    ckpt = OUT / "models" / run_id / "sft" / "best_model.pth"
    row: Dict[str, Any] = {
        "run_id": run_id,
        "kind": kind,
        "seed": seed,
        "head_lr": head_lr,
        "wall_time_s": elapsed,
        "log_path": str(log_path),
        "checkpoint": str(ckpt) if ckpt.exists() else "",
        "status": status,
        "failure_reason": failure_reason,
        "finished_at_utc": _utc(),
    }
    if status != "ok" or not ckpt.exists():
        row["status"] = "failed"
        if not failure_reason:
            row["failure_reason"] = "missing best_model.pth"
        return row

    try:
        gate = offline_gate(kind, ckpt, OUT / "offline_gates" / run_id)
        row["offline_gate"] = gate
        row["status"] = "ok_gated"
    except Exception as exc:  # noqa: BLE001
        row["status"] = "offline_gate_failed"
        row["failure_reason"] = repr(exc)
        row["offline_gate_traceback"] = traceback.format_exc()
    return row


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    audit = require_freeze_audit()
    proto = assert_canonical_protocol()
    protocol_sha = proto["sha256"]
    split_meta = json.loads(SPLIT_META.read_text(encoding="utf-8"))
    split_meta["split_dir"] = str(SPLIT_DIR)

    # Per seed: B0 then H1 so shared-module RNG seed is paired identically at setup_model.
    schedule = [(seed, kind) for seed in PHASE2_SEEDS for kind in KINDS]
    results: List[Dict[str, Any]] = []
    (OUT / "schedule.json").write_text(
        json.dumps(
            {
                "schedule": [{"seed": s, "kind": k} for s, k in schedule],
                "head_lr": PHASE2_SELECTED_HEAD_LR,
                "feature_lr": PHASE2_FEATURE_LR,
                "fusion_lr": PHASE2_FUSION_LR,
                "freeze_audit": str(AUDIT_JSON),
                "protocol_sha256": protocol_sha,
                "split_hash": split_meta.get("split_hash"),
                "started_at_utc": _utc(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    for seed, kind in schedule:
        print(f"\n======== TRAIN {kind} seed={seed} head_lr={PHASE2_SELECTED_HEAD_LR} ========", flush=True)
        row = launch_one(kind, int(seed), split_meta, protocol_sha)
        results.append(row)
        (OUT / "results_partial.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({k: row.get(k) for k in ("run_id", "status", "failure_reason", "wall_time_s")}, indent=2), flush=True)
        if row["status"] != "ok_gated":
            fail_path = OUT / "STOPPED.json"
            fail_path.write_text(
                json.dumps(
                    {
                        "stopped": True,
                        "failed_run": row,
                        "completed": results[:-1],
                        "next_forbidden": [
                            "development_validation_set_94_eval",
                            "untouched_test",
                            "H2-H6",
                        ],
                        "stopped_at_utc": _utc(),
                    },
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"STOP: {row['run_id']} status={row['status']}", flush=True)
            return 2

    summary = {
        "status": "six_runs_passed",
        "n_runs": len(results),
        "head_lr": PHASE2_SELECTED_HEAD_LR,
        "seeds": list(PHASE2_SEEDS),
        "runs": results,
        "freeze_audit_passed": True,
        "next_allowed": ["development_validation_set_94_readonly"],
        "still_forbidden": ["untouched_test", "H2-H6"],
        "note": "Do not treat internal_val as paper main result. 94-eval is next readonly job.",
        "finished_at_utc": _utc(),
    }
    (OUT / "three_seed_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": summary["status"], "n_runs": 6}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
