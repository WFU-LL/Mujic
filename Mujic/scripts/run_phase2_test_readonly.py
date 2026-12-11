#!/usr/bin/env python3
"""Phase-2 ONE-SHOT readonly eval on untouched_test (187 patients).

Requires analysis freeze manifest. Same job evaluates B0/H1 × seeds {42,3407,2025}
six best checkpoints, then reports three-seed ensembles, Δ bootstrap, and LFCHD
invariance on the B0 ensemble.

Forbidden: training, tuning, checkpoint edits, H2–H6, model changes from test,
re-running after test_readonly_report.json exists.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from mujic.run_phase2_internal_lr import (  # noqa: E402
    BATCH_SIZE,
    OFFLINE_NUM_WORKERS,
    PHASE2_MODEL_INIT_SEED,
    _prepare_phase2_model,
    build_phase2_internal_val_loader,
    seed_phase2_model_init,
)
from mujic.checkpoint import (  # noqa: E402
    LOADER_VERSION,
    load_joint_checkpoint,
)
from mujic.constants import LABEL_ORDER  # noqa: E402
from mujic.evaluate_joint_leaf import (  # noqa: E402
    evaluate_joint_leaf,
)
from mujic.lfchd import (  # noqa: E402
    apply_lfchd_to_ensemble_csv,
)
from mujic.phase2_protocol_checks import (  # noqa: E402
    BOOTSTRAP_N,
    BOOTSTRAP_SEED,
    DATA_ROLE_UNTOUCHED_TEST,
    PHASE2_SEEDS,
    average_seed_patient_probs,
    assert_test_set_untouched,
    engineering_tolerance_gate,
    paired_bootstrap_delta_macro_f1,
    statistical_noninferiority_gate,
    statistical_superiority_gate,
)

THREE_SEED = ROOT / "mujic/gate_runs/phase2_three_seed"
AUDIT_JSON = (
    ROOT
    / "mujic/gate_runs/phase2_internal_lr"
    / "config_freeze_audit"
    / "config_freeze_audit.json"
)
DEV94_CSV = ROOT / "examples/splits/seed_42/val.csv"
TEST_CSV = ROOT / "examples/splits/seed_42/test.csv"
OUT = THREE_SEED.parent / "phase2_test_readonly"
FREEZE_DIR = OUT / "analysis_freeze"
FREEZE_MANIFEST = FREEZE_DIR / "analysis_freeze_manifest.json"
REPORT_JSON = OUT / "test_readonly_report.json"
REPORT_MD = OUT / "test_readonly_report.md"
TEMPLATE = FREEZE_DIR / "report_template.md"
KINDS = ("b0", "h1")
LABELS = [0, 1, 2, 3, 4]
EXPECTED_N = 187
COMUT_CLASSES = {3: "EGFR19_TP53", 4: "EGFR21_TP53"}


def _patch_fusion_dtype_cast(model) -> None:
    import types

    fl = model.fusion_layer
    if getattr(fl, "_phase2_dtype_patched", False):
        return
    orig = type(fl).forward

    def forward(
        self,
        image_features=None,
        text_features=None,
        clinical_features=None,
        knowledge_features=None,
        pathology_features=None,
    ):
        def cast(x, mod):
            if x is None or mod is None:
                return x
            return x.to(dtype=mod[0].weight.dtype)

        return orig(
            self,
            image_features=cast(image_features, getattr(self, "image_proj", None)),
            text_features=cast(text_features, getattr(self, "text_proj", None)),
            clinical_features=cast(clinical_features, getattr(self, "clinical_proj", None)),
            knowledge_features=cast(knowledge_features, getattr(self, "knowledge_proj", None)),
            pathology_features=cast(pathology_features, getattr(self, "pathology_proj", None)),
        )

    fl.forward = types.MethodType(forward, fl)
    fl._phase2_dtype_patched = True


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def multiclass_nll(y: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def multiclass_brier(y: np.ndarray, probs: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def expected_calibration_error(y: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def patient_metrics(y: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    pred = probs.argmax(axis=1)
    recalls = recall_score(y, pred, labels=LABELS, average=None, zero_division=0)
    try:
        y_bin = label_binarize(y, classes=LABELS)
        macro_auc = float(roc_auc_score(y_bin, probs, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auc = float("nan")
    return {
        "patient_macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_auc": macro_auc,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "nll": multiclass_nll(y, probs),
        "brier": multiclass_brier(y, probs),
        "ece": expected_calibration_error(y, probs),
        "per_class_recall": {LABEL_ORDER[i]: float(recalls[i]) for i in range(5)},
        "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),
        "pred_counts": {LABEL_ORDER[i]: int((pred == i).sum()) for i in range(5)},
        "true_counts": {LABEL_ORDER[i]: int((y == i).sum()) for i in range(5)},
    }


def patient_frame_from_slice(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, sub in frame.groupby("patient_id", sort=False):
        probs = sub[[f"prob_{i}" for i in range(5)]].mean().to_numpy(dtype=np.float64)
        y = int(sub["true_label"].iloc[0])
        rows.append(
            {
                "patient_id": str(pid),
                "true_label": y,
                "pred_label": int(probs.argmax()),
                **{f"prob_{i}": float(probs[i]) for i in range(5)},
            }
        )
    return pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)


def verify_analysis_freeze() -> Dict[str, Any]:
    if not FREEZE_MANIFEST.exists():
        raise RuntimeError(
            f"analysis freeze missing: {FREEZE_MANIFEST}. "
            "Run run_phase2_freeze_test_analysis.py first."
        )
    manifest = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    if not manifest.get("analysis_frozen"):
        raise RuntimeError("analysis_freeze_manifest.analysis_frozen is not True")
    # Re-hash locked surface; refuse drift after freeze.
    digest = hashlib.sha256()
    for rel, meta in manifest["files"].items():
        path = ROOT / rel
        if not path.exists():
            raise RuntimeError(f"frozen file missing: {path}")
        sha = _sha256_file(path)
        if sha != meta["sha256"]:
            raise RuntimeError(f"analysis surface drifted after freeze: {rel}")
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha.encode("utf-8"))
        digest.update(b"\n")
    if digest.hexdigest() != manifest["analysis_freeze_sha256"]:
        raise RuntimeError("analysis_freeze_sha256 mismatch (surface drifted)")
    assert_test_set_untouched(test_accessed=True, analysis_frozen=True)
    return manifest


def require_prerequisites() -> Dict[str, Any]:
    if REPORT_JSON.exists():
        raise RuntimeError(
            f"ONE-SHOT already completed: {REPORT_JSON} exists. "
            "Re-running untouched test is forbidden by protocol."
        )
    freeze = verify_analysis_freeze()
    if not AUDIT_JSON.exists():
        raise RuntimeError(f"config freeze audit missing: {AUDIT_JSON}")
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    if not audit.get("audit_passed"):
        raise RuntimeError("config freeze audit not passed")
    summary = json.loads((THREE_SEED / "three_seed_summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "six_runs_passed":
        raise RuntimeError(f"three-seed status={summary.get('status')} not six_runs_passed")
    runs = summary.get("runs") or summary.get("results") or []
    ok = [r for r in runs if r.get("status") == "ok_gated"]
    if len(ok) != 6:
        raise RuntimeError(f"expected 6 ok_gated runs, got {len(ok)}")
    return {"audit": audit, "summary": summary, "analysis_freeze": freeze}


def ckpt_path(kind: str, seed: int) -> Path:
    return THREE_SEED / "models" / f"p2_{kind}_hlr3e-4_seed{seed}" / "sft" / "best_model.pth"


def evaluate_one(
    kind: str,
    seed: int,
    df_test: pd.DataFrame,
    device: torch.device,
    tokenizer,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    ckpt = ckpt_path(kind, seed)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    loader, _ds, _tok = build_phase2_internal_val_loader(
        TEST_CSV.parent,
        batch_size=BATCH_SIZE,
        num_workers=OFFLINE_NUM_WORKERS,
        df=df_test,
        tokenizer=tokenizer,
    )
    seed_phase2_model_init(PHASE2_MODEL_INIT_SEED)
    model = _prepare_phase2_model(kind, device)
    blob, load_report = load_joint_checkpoint(model, ckpt, expected_kind=kind)
    cov = load_report.get("coverage") or {}
    if cov.get("head_tensor_ratio") != 1.0:
        raise RuntimeError(f"{kind} seed{seed}: head coverage != 100%")
    if cov.get("experimental_module_tensor_ratio") != 1.0:
        raise RuntimeError(f"{kind} seed{seed}: experimental module coverage != 100%")
    if not blob.get("experimental_modules_only"):
        raise RuntimeError(f"{kind} seed{seed}: not experimental_modules_only")
    _patch_fusion_dtype_cast(model)
    model.eval()
    result = evaluate_joint_leaf(
        model,
        loader,
        device,
        kind=kind,
        split_hash="untouched_test",
        expected_split_hash=None,
        enforce_expected_counts=False,
        distributed_gather=False,
    )
    frame = result["slice_frame"]
    pf = patient_frame_from_slice(frame)
    if len(pf) != EXPECTED_N:
        raise RuntimeError(f"expected {EXPECTED_N} patients, got {len(pf)}")
    y = pf["true_label"].to_numpy(dtype=np.int64)
    probs = pf[[f"prob_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
    metrics = patient_metrics(y, probs)
    meta = {
        "kind": kind,
        "seed": seed,
        "run_id": f"p2_{kind}_hlr3e-4_seed{seed}",
        "checkpoint": str(ckpt),
        "checkpoint_sha256": _sha256_file(ckpt),
        "loader_version": load_report.get("loader_version") or LOADER_VERSION,
        "load_coverage": cov,
        "n_patients": int(len(pf)),
        "data_role": DATA_ROLE_UNTOUCHED_TEST,
        **metrics,
    }
    del model
    torch.cuda.empty_cache()
    return meta, pf


def mean_std(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def bootstrap_comutation(
    y: np.ndarray,
    probs: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    pred = probs.argmax(axis=1)
    rng = np.random.default_rng(seed)
    n = len(y)
    out: Dict[str, Any] = {}
    for cls, name in COMUT_CLASSES.items():
        true_n = int((y == cls).sum())
        recalls = np.empty(n_boot, dtype=np.float64)
        pred_ns = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yi, pi = y[idx], pred[idx]
            mask = yi == cls
            recalls[i] = float((pi[mask] == cls).mean()) if mask.any() else float("nan")
            pred_ns[i] = float((pi == cls).sum())
        r_point = float((pred[y == cls] == cls).mean()) if true_n else float("nan")
        out[name] = {
            "true_n": true_n,
            "pred_n": int((pred == cls).sum()),
            "recall": r_point,
            "recall_ci95": [
                float(np.nanquantile(recalls, 0.025)),
                float(np.nanquantile(recalls, 0.975)),
            ],
            "pred_n_ci95": [
                float(np.quantile(pred_ns, 0.025)),
                float(np.quantile(pred_ns, 0.975)),
            ],
            "bootstrap_n": n_boot,
            "bootstrap_seed": seed,
        }
    return out


def fill_report_md(report: Dict[str, Any], lfchd: Dict[str, Any]) -> str:
    tpl = TEMPLATE.read_text(encoding="utf-8")
    ens = report["ensemble"]
    boot = report["bootstrap"]
    gates = report["gates"]
    stab = report["mean_sd_stability_only"]
    repl = {
        "{{ANALYSIS_FREEZE_SHA256}}": report["analysis_freeze_sha256"],
        "{{TEST_CSV_SHA256}}": report["csv_sha256"],
        "{{FINISHED_AT_UTC}}": report["finished_at_utc"],
        "{{B0_ENS_F1}}": f"{ens['b0']['patient_macro_f1']:.6f}",
        "{{B0_ENS_ACC}}": f"{ens['b0']['accuracy']:.6f}",
        "{{B0_ENS_AUC}}": f"{ens['b0']['macro_auc']:.6f}",
        "{{H1_ENS_F1}}": f"{ens['h1']['patient_macro_f1']:.6f}",
        "{{H1_ENS_ACC}}": f"{ens['h1']['accuracy']:.6f}",
        "{{H1_ENS_AUC}}": f"{ens['h1']['macro_auc']:.6f}",
        "{{DELTA_F1}}": f"{ens['delta_h1_minus_b0_macro_f1']:.6f}",
        "{{BOOT_CI95}}": str(boot["ci95"]),
        "{{GATE_ENG}}": "PASS" if gates["engineering_tolerance"]["passed"] else "FAIL",
        "{{GATE_NONINF}}": "PASS" if gates["statistical_noninferiority"]["passed"] else "FAIL",
        "{{GATE_SUPER}}": "PASS" if gates["statistical_superiority"]["passed"] else "FAIL",
        "{{LFCHD_N_UNCHANGED}}": str(lfchd["n_prediction_unchanged"]),
        "{{LFCHD_MAX_ABS}}": f"{lfchd['max_reconstruction_abs_diff']:.3e}",
        "{{LFCHD_F1}}": f"{lfchd['macro_f1']:.6f}",
        "{{B0_MEAN_SD_F1}}": (
            f"{stab['b0']['patient_macro_f1']['mean']:.6f}±{stab['b0']['patient_macro_f1']['std']:.6f}"
        ),
        "{{H1_MEAN_SD_F1}}": (
            f"{stab['h1']['patient_macro_f1']['mean']:.6f}±{stab['h1']['patient_macro_f1']['std']:.6f}"
        ),
    }
    out = tpl
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    pre = require_prerequisites()
    freeze = pre["analysis_freeze"]

    df_test = pd.read_csv(TEST_CSV)
    n_pat = int(df_test["patient_id"].nunique())
    if n_pat != EXPECTED_N:
        raise RuntimeError(f"test patients={n_pat}, expected {EXPECTED_N}")
    if TEST_CSV.resolve() == DEV94_CSV.resolve():
        raise RuntimeError("refusing to eval: test.csv identical to val.csv")
    val_ids = set(pd.read_csv(DEV94_CSV, usecols=["patient_id"])["patient_id"].astype(str))
    test_ids = set(df_test["patient_id"].astype(str))
    if val_ids & test_ids:
        raise RuntimeError("test set overlaps development_validation_set_94 patient ids")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("test-readonly eval requires CUDA")

    from transformers import AutoTokenizer
    from config import config as proj_config

    tokenizer = AutoTokenizer.from_pretrained(
        proj_config.MODEL_CONFIG["qwen"]["model_name"], trust_remote_code=True
    )

    single: Dict[str, Dict[str, Any]] = {}
    frames: Dict[str, pd.DataFrame] = {}
    for kind in KINDS:
        for seed in PHASE2_SEEDS:
            key = f"{kind}_seed{seed}"
            print(f"==== TEST EVAL {key} ====", flush=True)
            meta, pf = evaluate_one(kind, seed, df_test, device, tokenizer)
            single[key] = meta
            frames[key] = pf
            pf.to_csv(OUT / f"patient_probs_{key}.csv", index=False)
            print(
                f"  F1={meta['patient_macro_f1']:.4f} Acc={meta['accuracy']:.4f} "
                f"AUC={meta['macro_auc']:.4f} cov_mod={meta['load_coverage']['experimental_module_tensor_ratio']}",
                flush=True,
            )

    base_pids = list(frames["b0_seed42"]["patient_id"])
    for k, pf in frames.items():
        if list(pf["patient_id"]) != base_pids:
            raise RuntimeError(f"patient_id order mismatch: {k}")
    y = frames["b0_seed42"]["true_label"].to_numpy(dtype=np.int64)

    ens: Dict[str, np.ndarray] = {}
    ens_meta: Dict[str, Any] = {}
    for kind in KINDS:
        probs_list = [
            frames[f"{kind}_seed{s}"][[f"prob_{i}" for i in range(5)]].to_numpy(dtype=np.float64)
            for s in PHASE2_SEEDS
        ]
        p_ens = average_seed_patient_probs(probs_list)
        ens[kind] = p_ens
        m = patient_metrics(y, p_ens)
        ens_meta[kind] = m
        pred = p_ens.argmax(axis=1)
        pdf = pd.DataFrame(
            {
                "patient_id": base_pids,
                "true_label": y,
                "pred_label": pred,
                **{f"prob_{i}": p_ens[:, i] for i in range(5)},
            }
        )
        pdf.to_csv(OUT / f"ensemble_patient_probs_{kind}.csv", index=False)

    paired = pd.DataFrame(
        {
            "patient_id": base_pids,
            "true_label": y,
            "pred_b0": ens["b0"].argmax(axis=1),
            "pred_h1": ens["h1"].argmax(axis=1),
            **{f"b0_prob_{i}": ens["b0"][:, i] for i in range(5)},
            **{f"h1_prob_{i}": ens["h1"][:, i] for i in range(5)},
        }
    )
    paired.to_csv(OUT / "paired_ensemble_predictions.csv", index=False)

    # LFCHD on B0 ensemble (primary leaf predictor)
    lfchd_csv = OUT / "patient_probs_b0_ensemble_leaf_first_hierarchy.csv"
    lfchd = dict(
        apply_lfchd_to_ensemble_csv(
            str(OUT / "ensemble_patient_probs_b0.csv"),
            str(lfchd_csv),
        )
    )
    if lfchd["n_prediction_unchanged"] != EXPECTED_N:
        raise RuntimeError(
            f"LFCHD changed predictions: unchanged={lfchd['n_prediction_unchanged']}/{EXPECTED_N}"
        )

    delta = float(ens_meta["h1"]["patient_macro_f1"] - ens_meta["b0"]["patient_macro_f1"])
    boot = paired_bootstrap_delta_macro_f1(
        y,
        probs_b0=ens["b0"],
        probs_h1=ens["h1"],
        n_boot=BOOTSTRAP_N,
        seed=BOOTSTRAP_SEED,
    )
    eng = engineering_tolerance_gate(
        ens_meta["h1"]["patient_macro_f1"], ens_meta["b0"]["patient_macro_f1"]
    )
    noninf = statistical_noninferiority_gate(boot["ci95"], point_h1_minus_b0=delta)
    superi = statistical_superiority_gate(boot["ci95"], point_h1_minus_b0=delta)
    comut_h1 = bootstrap_comutation(y, ens["h1"])
    comut_b0 = bootstrap_comutation(y, ens["b0"])

    stability: Dict[str, Any] = {}
    for kind in KINDS:
        keys = [f"{kind}_seed{s}" for s in PHASE2_SEEDS]
        stability[kind] = {
            "patient_macro_f1": mean_std([single[k]["patient_macro_f1"] for k in keys]),
            "accuracy": mean_std([single[k]["accuracy"] for k in keys]),
            "macro_auc": mean_std([single[k]["macro_auc"] for k in keys]),
            "balanced_accuracy": mean_std([single[k]["balanced_accuracy"] for k in keys]),
            "nll": mean_std([single[k]["nll"] for k in keys]),
            "brier": mean_std([single[k]["brier"] for k in keys]),
            "ece": mean_std([single[k]["ece"] for k in keys]),
        }

    true_counts = {LABEL_ORDER[i]: int((y == i).sum()) for i in range(5)}
    report = {
        "started_at_utc": _utc(),
        "status": "readonly_complete_stop",
        "data_role": DATA_ROLE_UNTOUCHED_TEST,
        "note": (
            "ONE-SHOT untouched test evaluation after analysis freeze. "
            "Results must not feed back into model or config changes."
        ),
        "csv": str(TEST_CSV),
        "csv_sha256": _sha256_file(TEST_CSV),
        "n_patients": EXPECTED_N,
        "true_counts": true_counts,
        "loader_version": LOADER_VERSION,
        "analysis_freeze_sha256": freeze["analysis_freeze_sha256"],
        "forbidden_actions": [
            "no_train",
            "no_tune",
            "no_checkpoint_edit",
            "no_H2_H6",
            "no_model_change_from_test",
            "no_rerun_after_report",
        ],
        "prerequisites": {
            "freeze_audit_passed": True,
            "six_runs_passed": True,
            "analysis_frozen": True,
            "selected_head_lr": (pre["audit"].get("locked") or {}).get("selected_head_lr"),
        },
        "single_seed": single,
        "mean_sd_stability_only": stability,
        "ensemble": {
            "b0": ens_meta["b0"],
            "h1": ens_meta["h1"],
            "delta_h1_minus_b0_macro_f1": delta,
        },
        "bootstrap": boot,
        "gates": {
            "engineering_tolerance": {
                "passed": eng.passed,
                "delta": eng.delta,
                "detail": eng.detail,
            },
            "statistical_noninferiority": {
                "passed": noninf.passed,
                "delta": noninf.delta,
                "detail": noninf.detail,
            },
            "statistical_superiority": {
                "passed": superi.passed,
                "delta": superi.delta,
                "detail": superi.detail,
            },
        },
        "lfchd_b0_ensemble": lfchd,
        "co_mutation": {
            "true_n": {name: int((y == cls).sum()) for cls, name in COMUT_CLASSES.items()},
            "h1_ensemble": comut_h1,
            "b0_ensemble": comut_b0,
        },
        "stop": "STOP_NO_MODEL_CHANGE",
        "finished_at_utc": _utc(),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT_MD.write_text(fill_report_md(report, lfchd), encoding="utf-8")

    print("\n========== TEST READONLY SUMMARY ==========", flush=True)
    for kind in KINDS:
        for seed in PHASE2_SEEDS:
            k = f"{kind}_seed{seed}"
            m = single[k]
            print(
                f"SINGLE {k}: MacroF1={m['patient_macro_f1']:.6f} Acc={m['accuracy']:.6f} "
                f"MacroAUC={m['macro_auc']:.6f} BalAcc={m['balanced_accuracy']:.6f} "
                f"NLL={m['nll']:.6f} Brier={m['brier']:.6f} ECE={m['ece']:.6f}",
                flush=True,
            )
    for kind in KINDS:
        s = stability[kind]
        print(
            f"MEAN_SD {kind}: MacroF1={s['patient_macro_f1']['mean']:.6f}±{s['patient_macro_f1']['std']:.6f} "
            f"Acc={s['accuracy']['mean']:.6f}±{s['accuracy']['std']:.6f} "
            f"AUC={s['macro_auc']['mean']:.6f}±{s['macro_auc']['std']:.6f}",
            flush=True,
        )
    for kind in KINDS:
        m = ens_meta[kind]
        print(
            f"ENSEMBLE {kind}: MacroF1={m['patient_macro_f1']:.6f} Acc={m['accuracy']:.6f} "
            f"MacroAUC={m['macro_auc']:.6f} BalAcc={m['balanced_accuracy']:.6f} "
            f"NLL={m['nll']:.6f} Brier={m['brier']:.6f} ECE={m['ece']:.6f}",
            flush=True,
        )
    print(f"DELTA H1-B0 MacroF1={delta:.6f}", flush=True)
    print(
        f"BOOTSTRAP CI95={boot['ci95']} n={boot['n_bootstrap']} seed={boot['seed']} method={boot['ci_method']}",
        flush=True,
    )
    print(
        f"LFCHD B0: unchanged={lfchd['n_prediction_unchanged']}/{EXPECTED_N} "
        f"max_abs={lfchd['max_reconstruction_abs_diff']:.3e} F1={lfchd['macro_f1']:.6f}",
        flush=True,
    )
    print(
        f"GATE engineering_tolerance: {'PASS' if eng.passed else 'FAIL'} ({eng.detail})",
        flush=True,
    )
    print(
        f"GATE statistical_noninferiority: {'PASS' if noninf.passed else 'FAIL'} ({noninf.detail})",
        flush=True,
    )
    print(
        f"GATE statistical_superiority: {'PASS' if superi.passed else 'FAIL'} ({superi.detail})",
        flush=True,
    )
    print(f"TRUE_COUNTS={true_counts}", flush=True)
    print("STOP: untouched test readonly complete; no model changes.", flush=True)


if __name__ == "__main__":
    main()
