#!/usr/bin/env python3
"""Phase-2 preflight + internal LR matrix. Stops after shared LR selection.

Strictly follows canonical phase2_protocol.md.
Does NOT evaluate development_validation_set_94, test, or start 3-seed / H2–H6.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from config import config  # noqa: E402
from dataset import MultimodalCancerDataset, custom_collate_fn  # noqa: E402
from mujic.adapter import (  # noqa: E402
    attach_joint_leaf_classifier,
)
from mujic.checkpoint import config_hash  # noqa: E402
from mujic.constants import (  # noqa: E402
    HEAD_BY_KIND,
    LABEL_ORDER,
)
from mujic.decode import patient_macro_f1  # noqa: E402
from mujic.phase2_protocol_checks import (  # noqa: E402
    CANONICAL_PROTOCOL,
    CANONICAL_SHA_PATH,
    INTERNAL_SPLIT_SEED,
    INTERNAL_TRAIN_RATIO,
    PHASE2_FEATURE_LR,
    PHASE2_FUSION_LR,
    PHASE2_HEAD_LR_GRID,
    assert_canonical_protocol,
    make_internal_development_split,
    protocol_sha256,
    select_shared_head_lr,
    write_protocol_sha256,
)
from mujic.train_diag import (  # noqa: E402
    build_joint_param_groups,
    param_group_lrs,
    snapshot_named_params,
    verify_first_step,
)
from training import setup_model  # noqa: E402
from torchvision import transforms  # noqa: E402

OUT = ROOT / "mujic/gate_runs/phase2_internal_lr"
SEED42_SPLIT = ROOT / "examples/splits/seed_42"
EXPECTED_PROTOCOL_PREFIX = "a0ca98dc"
MAX_EPOCHS = 5
BATCH_SIZE = 4
N_GPUS = 4
DRY_RUN_BATCHES = 3
HEAD_LRS = list(PHASE2_HEAD_LR_GRID)
KINDS = ("b0", "h1")
# Offline must mirror train.py load_data val path (NOT utils.transforms.get_val_transforms,
# which adds ImageNet Normalize and shifts CT/mask by ~2.1 abs — the live/offline F1 fork).
OFFLINE_NUM_WORKERS = 0
# train.py set_seed(42) before setup_model; trainable-only ckpt does NOT store LoRA /
# fusion / adapter weights. Offline must re-seed identically or those frozen-but-random
# tensors differ → F1~0.10 and pass1≠pass2.
PHASE2_MODEL_INIT_SEED = 42


def seed_phase2_model_init(seed: int = PHASE2_MODEL_INIT_SEED) -> None:
    """Match train.py set_seed before setup_model (LoRA / fusion / adapter init)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def phase2_train_aligned_transforms():
    """Match train.py val_transform: Resize + ToTensor only (no Normalize)."""
    return transforms.Compose(
        [
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
        ]
    )


def phase2_mock_rag_retriever(knowledge_dim: int | None = None, silent_mode: bool = True):
    """Same MockRAGRetriever as train.py when use_knowledge=False (Phase-2).

    Note: MultimodalCancerDataset._get_rag_knowledge short-circuits any class whose
    name contains 'Mock' to the literal '无知识图谱数据', identical to graph_rag=None.
    We still pass the Mock object so offline construction mirrors train.py.
    """
    if knowledge_dim is None:
        knowledge_dim = int(config.MODEL_CONFIG["fusion"].get("knowledge_dim", 512))

    class MockRAGRetriever:
        def __init__(self, dim: int, silent: bool):
            self.knowledge_dim = dim
            self._silent_mode = silent

        def get_knowledge_features(self, patient_id, case_description):
            return {
                "features": torch.zeros(1, self.knowledge_dim),
                "relevance_score": torch.tensor(0.0),
            }

        def retrieve(self, patient_id, query=None):
            return "无可用的知识图谱数据"

        def __len__(self):
            return 0

        def __bool__(self):
            return True

        def __iter__(self):
            return iter([])

    return MockRAGRetriever(knowledge_dim, silent_mode)


def build_phase2_internal_val_loader(
    split_dir: Path,
    *,
    batch_size: int = BATCH_SIZE,
    num_workers: int = OFFLINE_NUM_WORKERS,
    csv_name: str = "val.csv",
    df: pd.DataFrame | None = None,
    tokenizer=None,
):
    """Shared internal-val DataLoader matching Phase-2 train val construction.

    Aligns: train-aligned transforms, Mock RAG, pathology on, vision default/cache,
    custom_collate_fn, batch_size=4. Offline uses num_workers=0 for determinism;
    keep distributed_gather=False on single-GPU offline evaluate_joint_leaf.
    """
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_CONFIG["qwen"]["model_name"], trust_remote_code=True
        )
    if df is None:
        df = pd.read_csv(Path(split_dir) / csv_name)
    rag = phase2_mock_rag_retriever()
    # enable_vision_analysis=True matches train.py default; precomputed cache is read
    # inside _get_vision_analysis regardless, so text tokens match live val.
    ds = MultimodalCancerDataset(
        df=df.reset_index(drop=True),
        image_transform=phase2_train_aligned_transforms(),
        tokenizer=tokenizer,
        graph_rag_retriever=rag,
        is_train=False,
        enable_vision_analysis=True,
        enable_pathology=True,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=custom_collate_fn,
    )
    return loader, ds, tokenizer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protocol() -> str:
    write_protocol_sha256()
    meta = assert_canonical_protocol()
    digest = meta["sha256"]
    if not digest.startswith(EXPECTED_PROTOCOL_PREFIX):
        raise RuntimeError(
            f"protocol SHA prefix mismatch: got {digest}, expected prefix {EXPECTED_PROTOCOL_PREFIX}"
        )
    recorded = CANONICAL_SHA_PATH.read_text(encoding="utf-8").strip()
    if recorded != digest:
        raise RuntimeError(f"sidecar SHA mismatch {recorded} != {digest}")
    return digest


def load_train_records() -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    train = pd.read_csv(SEED42_SPLIT / "train.csv")
    if "patient_id" not in train.columns or "label" not in train.columns:
        raise RuntimeError("train.csv must have patient_id and label")
    recs = [{"patient_id": str(r.patient_id), "label": int(r.label)} for r in train.itertuples()]
    return train, recs


def build_and_save_split(train_df: pd.DataFrame, recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    split = make_internal_development_split(
        recs, seed=INTERNAL_SPLIT_SEED, train_ratio=INTERNAL_TRAIN_RATIO
    )
    train_ids = set(split["train_fit_patient_ids"])
    val_ids = set(split["internal_val_patient_ids"])
    train_fit = train_df[train_df["patient_id"].astype(str).isin(train_ids)].copy()
    internal_val = train_df[train_df["patient_id"].astype(str).isin(val_ids)].copy()

    # one label per patient already enforced by make_internal_development_split
    def _dist(df: pd.DataFrame) -> Dict[str, int]:
        return {
            str(k): int(v)
            for k, v in df.drop_duplicates("patient_id")["label"].value_counts().sort_index().items()
        }

    meta = {
        **{k: split[k] for k in (
            "seed", "train_ratio", "unit", "stratify", "split_hash",
            "n_train_fit", "n_internal_val",
            "train_fit_patient_ids", "internal_val_patient_ids",
        )},
        "n_train_fit_slices": int(len(train_fit)),
        "n_internal_val_slices": int(len(internal_val)),
        "train_fit_class_dist": _dist(train_fit),
        "internal_val_class_dist": _dist(internal_val),
        "source_train_csv": str(SEED42_SPLIT / "train.csv"),
        "created_at_utc": _utc(),
    }

    split_dir = OUT / "internal_split_dir"
    split_dir.mkdir(parents=True, exist_ok=True)
    # train.py expects train.csv / val.csv — val here IS internal_val only
    train_fit.to_csv(split_dir / "train.csv", index=False)
    internal_val.to_csv(split_dir / "val.csv", index=False)
    # Explicitly do NOT write real test.csv content; placeholder blocked file
    (split_dir / "TEST_ACCESS_FORBIDDEN.txt").write_text(
        "untouched_test and development_validation_set_94 must not be used in Phase-2 internal LR.\n",
        encoding="utf-8",
    )

    manifest_rows = []
    for pid in sorted(train_ids):
        lab = int(train_df.loc[train_df["patient_id"].astype(str) == pid, "label"].iloc[0])
        nsl = int((train_df["patient_id"].astype(str) == pid).sum())
        manifest_rows.append({"patient_id": pid, "role": "train_fit", "label": lab, "n_slices": nsl})
    for pid in sorted(val_ids):
        lab = int(train_df.loc[train_df["patient_id"].astype(str) == pid, "label"].iloc[0])
        nsl = int((train_df["patient_id"].astype(str) == pid).sum())
        manifest_rows.append({"patient_id": pid, "role": "internal_val", "label": lab, "n_slices": nsl})
    man = pd.DataFrame(manifest_rows)
    man.to_csv(OUT / "internal_split_manifest.csv", index=False)
    (OUT / "internal_split_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    meta["split_dir"] = str(split_dir)
    return meta


def boundary_check_ids_only(internal_ids: set) -> Dict[str, Any]:
    """Intersection check using ONLY patient_id columns — no labels/images/features."""
    val_ids = set(
        pd.read_csv(SEED42_SPLIT / "val.csv", usecols=["patient_id"])["patient_id"].astype(str)
    )
    test_ids = set(
        pd.read_csv(SEED42_SPLIT / "test.csv", usecols=["patient_id"])["patient_id"].astype(str)
    )
    inter_val = sorted(internal_ids & val_ids)
    inter_test = sorted(internal_ids & test_ids)
    report = {
        "internal_n": len(internal_ids),
        "dev_validation_94_n_ids_only": len(val_ids),
        "test_n_ids_only": len(test_ids),
        "intersection_with_dev_validation_94": inter_val,
        "intersection_with_test": inter_test,
        "labels_or_images_loaded_from_94_or_test": False,
        "passed": len(inter_val) == 0 and len(inter_test) == 0,
    }
    if not report["passed"]:
        raise RuntimeError(
            f"data boundary failed: inter_94={inter_val[:5]} inter_test={inter_test[:5]}"
        )
    return report


def run_pathology_unit_tests() -> Dict[str, Any]:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName(
        "mujic.tests.test_hierarchical_joint.TestPathologyPolicy"
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError(f"pathology unit tests failed: failures={len(result.failures)} errors={len(result.errors)}")
    return {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "passed": True,
    }


def static_model_loss_checks() -> Dict[str, Any]:
    from mujic.adapter import JointLeafClassifier
    from mujic.heads import (
        DirectFiveClassHead,
        HierarchicalJointHead,
    )

    b0 = JointLeafClassifier(32, 64, kind="b0")
    h1 = JointLeafClassifier(32, 64, kind="h1")
    assert isinstance(b0.leaf_head, DirectFiveClassHead)
    assert isinstance(h1.leaf_head, HierarchicalJointHead)
    assert not hasattr(h1, "final_classifier")
    assert HEAD_BY_KIND["b0"] == "direct_5class"
    assert HEAD_BY_KIND["h1"] == "hierarchical_joint"
    x = torch.randn(4, 32)
    y = torch.tensor([0, 1, 2, 3])
    logits_b0 = b0(x)
    loss_b0, det_b0 = b0.compute_hierarchical_loss(y)
    assert logits_b0.shape == (4, 5)
    assert torch.isfinite(loss_b0)
    log_p = h1(x)
    loss_h1, det_h1 = h1.compute_hierarchical_loss(y)
    assert log_p.shape == (4, 5)
    assert det_h1["loss_mode"] == "h1_leaf_nll"
    assert "root_head" in dict(h1.leaf_head.named_modules()) or hasattr(h1.leaf_head, "root_head")
    return {
        "b0_head": "direct_5class",
        "h1_head": "hierarchical_joint",
        "h1_has_final_classifier": False,
        "disabled": [
            "PCGrad", "class_weights", "Focal", "KL", "MSE", "confidence",
            "label_smoothing", "temperature", "AMP",
        ],
        "feature_lr": PHASE2_FEATURE_LR,
        "fusion_lr": PHASE2_FUSION_LR,
        "passed": True,
        "b0_loss_ok": True,
        "h1_loss_ok": True,
    }


def _prepare_phase2_model(kind: str, device: torch.device):
    config.CLASSIFIER_CONFIG = getattr(config, "CLASSIFIER_CONFIG", {}) or {}
    config.CLASSIFIER_CONFIG["joint_leaf"] = kind
    config.MODEL_CONFIG.setdefault("pathology", {})["fuse_logits"] = False
    config.TRAIN_CONFIG["fp16"] = False
    config.TRAIN_CONFIG["label_smoothing"] = 0.0
    config.TRAIN_CONFIG["use_class_weights"] = False
    config.TRAIN_CONFIG["use_focal_loss"] = False
    model = setup_model(config, unfreeze_dino_layers=0)
    attach_joint_leaf_classifier(model, kind)
    for name, param in model.named_parameters():
        bare = name.replace("module.", "")
        param.requires_grad = (
            "classifier.leaf_head" in bare or "classifier.feature_extractor" in bare
        )
    model = model.to(device)
    return model


def dry_run_kind(
    kind: str,
    split_dir: Path,
    head_lr: float = 3e-4,
) -> Dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("dry-run requires CUDA")
    torch.cuda.reset_peak_memory_stats(device)

    train_df = pd.read_csv(split_dir / "train.csv")
    val_df = pd.read_csv(split_dir / "val.csv")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_CONFIG["qwen"]["model_name"], trust_remote_code=True
    )
    rag = phase2_mock_rag_retriever()
    ds = MultimodalCancerDataset(
        df=train_df.head(max(BATCH_SIZE * DRY_RUN_BATCHES, BATCH_SIZE)),
        image_transform=phase2_train_aligned_transforms(),
        tokenizer=tokenizer,
        graph_rag_retriever=rag,
        is_train=True,
        enable_vision_analysis=True,
        enable_pathology=True,
    )
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=OFFLINE_NUM_WORKERS,
        collate_fn=custom_collate_fn,
    )
    model = _prepare_phase2_model(kind, device)
    groups, report = build_joint_param_groups(
        model, head_lr=head_lr, feature_lr=PHASE2_FEATURE_LR, fusion_lr=PHASE2_FUSION_LR
    )
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    lrs = param_group_lrs(opt)
    for k, lr in lrs.items():
        if lr < 0:
            raise RuntimeError(f"negative lr {k}={lr}")
    if abs(lrs.get("head", -1) - head_lr) > 1e-15:
        raise RuntimeError(f"head lr mismatch {lrs}")
    if abs(lrs.get("feature_extractor", -1) - PHASE2_FEATURE_LR) > 1e-15:
        raise RuntimeError(f"feature lr mismatch {lrs}")
    if "fusion_other" in lrs and abs(lrs["fusion_other"]) > 1e-15:
        raise RuntimeError("fusion_lr must be 0 and group absent or zero")

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    frozen_n = sum(p.numel() for _, p in model.named_parameters() if not p.requires_grad)
    train_n = sum(p.numel() for _, p in trainable)
    if not trainable:
        raise RuntimeError("no trainable params")

    head_params = [p for n, p in trainable if "classifier.leaf_head" in n]
    before = [p.detach().clone() for p in head_params]

    t0 = time.time()
    n_batches = 0
    model.train()
    for batch in loader:
        if n_batches >= DRY_RUN_BATCHES:
            break
        ct = batch["ct_image"].to(device)
        mask = batch["mask_image"].to(device)
        labels = batch["label"].to(device).long()
        text = (batch["input_ids"].to(device), batch["attention_mask"].to(device))
        clin = batch["clinical_features"].to(device)
        path = batch.get("pathology_image")
        if path is not None:
            path = path.to(device)
        hp = batch.get("has_pathology")
        n_sl = batch.get("pathology_n_slides")
        if isinstance(n_sl, torch.Tensor):
            n_sl = n_sl.to(device)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(
            ct_images=ct,
            mask_images=mask,
            pathology_images=path,
            text_inputs=text,
            clinical_features=clin,
            knowledge_features=None,
            has_pathology=hp,
            pathology_n_slides=n_sl,
        )
        if kind == "b0":
            loss = F.cross_entropy(logits, labels)
        else:
            loss, _ = model.classifier.compute_hierarchical_loss(labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"dry-run non-finite loss: {loss}")
        loss.backward()
        opt.step()
        if n_batches == 0:
            step_info = verify_first_step(head_params, before, opt, group_name="head")
        n_batches += 1
    elapsed = time.time() - t0
    peak = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    # quick val aggregate on tiny subset (same builder contract as offline re-eval)
    model.eval()
    val_loader, _val_ds, _ = build_phase2_internal_val_loader(
        split_dir,
        batch_size=BATCH_SIZE,
        num_workers=OFFLINE_NUM_WORKERS,
        df=val_df.head(BATCH_SIZE),
        tokenizer=tokenizer,
    )
    with torch.no_grad():
        for batch in val_loader:
            ct = batch["ct_image"].to(device)
            mask = batch["mask_image"].to(device)
            labels = batch["label"].to(device).long()
            text = (batch["input_ids"].to(device), batch["attention_mask"].to(device))
            clin = batch["clinical_features"].to(device)
            path = batch.get("pathology_image")
            if path is not None:
                path = path.to(device)
            logits, _ = model(
                ct_images=ct,
                mask_images=mask,
                pathology_images=path,
                text_inputs=text,
                clinical_features=clin,
                knowledge_features=None,
                has_pathology=batch.get("has_pathology"),
                pathology_n_slides=batch.get("pathology_n_slides"),
            )
            _ = logits.argmax(-1)
            break

    batch_time = elapsed / max(n_batches, 1)
    steps_per_epoch = max(1, len(train_df) // (BATCH_SIZE * N_GPUS))
    return {
        "kind": kind,
        "device": str(device),
        "lrs": lrs,
        "param_group_report": report,
        "n_trainable_tensors": len(trainable),
        "n_trainable_params": int(train_n),
        "n_frozen_params": int(frozen_n),
        "trainable_names_sample": [n for n, _ in trainable[:12]],
        "first_step": step_info,
        "peak_mem_gb": peak,
        "batch_time_s": batch_time,
        "est_epoch_time_s": batch_time * steps_per_epoch,
        "dry_run_batches": n_batches,
        "for_lr_selection": False,
        "for_paper": False,
        "passed": True,
    }


def write_run_config(kind: str, head_lr: float, split_meta: Dict[str, Any], protocol_sha: str) -> Tuple[Path, str]:
    run_id = f"p2_{kind}_hlr{head_lr:.0e}_seed42".replace("-", "m")
    # normalize run id: p2_b0_hlr1e-04 -> use fixed names
    run_id = f"p2_{kind}_head{str(head_lr).replace('.', 'p')}_seed42"
    cfg = {
        "run_id": run_id,
        "phase": "phase2_internal_lr_matrix",
        "status": "DRAFT_MATRIX_RUN",
        "protocol_sha256": protocol_sha,
        "head_type": HEAD_BY_KIND[kind],
        "joint_leaf": kind,
        "head_lr": head_lr,
        "feature_lr": PHASE2_FEATURE_LR,
        "fusion_lr": PHASE2_FUSION_LR,
        "seed": 42,
        "split_hash": split_meta["split_hash"],
        "split_dir": split_meta["split_dir"],
        "expected_val_patients": split_meta["n_internal_val"],
        "max_epochs": MAX_EPOCHS,
        "batch_size_per_gpu": BATCH_SIZE,
        "n_gpus": N_GPUS,
        "amp": False,
        "selection_metric": "internal_val_patient_macro_f1",
        "early_stop_metric": "internal_val_patient_macro_f1",
        "forbidden": ["development_validation_set_94", "untouched_test", "H2-H6"],
        "pcgrad": False,
        "class_weights": False,
        "focal": False,
        "kl": False,
        "mse": False,
        "confidence": False,
        "label_smoothing": 0.0,
    }
    ch = config_hash(cfg)
    cfg["config_hash"] = ch
    path = OUT / "configs" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path, run_id


def launch_train(kind: str, head_lr: float, split_meta: Dict[str, Any], run_id: str) -> Dict[str, Any]:
    env = os.environ.copy()
    env.update(
        {
            "HIKNOW_PHASE2_INTERNAL_LR": "1",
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
    except Exception as e:
        status = "failed"
        failure_reason = repr(e)
        log_path.write_text(log_path.read_text(encoding="utf-8") + "\n" + traceback.format_exc(), encoding="utf-8")
    elapsed = time.time() - t0
    ckpt = OUT / "models" / run_id / "sft" / "best_model.pth"
    row = {
        "run_id": run_id,
        "head_type": HEAD_BY_KIND[kind],
        "joint_leaf": kind,
        "head_lr": head_lr,
        "feature_lr": PHASE2_FEATURE_LR,
        "fusion_lr": PHASE2_FUSION_LR,
        "seed": 42,
        "split_hash": split_meta["split_hash"],
        "wall_time_s": elapsed,
        "log_path": str(log_path),
        "checkpoint": str(ckpt) if ckpt.exists() else "",
        "checkpoint_sha256": _sha256_file(ckpt) if ckpt.exists() else "",
        "status": status,
        "failure_reason": failure_reason,
    }
    # Persist failure record without silent overwrite of prior failures
    fail_dir = OUT / "failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    if status != "ok":
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        (fail_dir / f"{run_id}_{ts}.json").write_text(
            json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return row


def parse_metrics_from_log(log_path: Path) -> Dict[str, Any]:
    """Best-effort parse of joint evaluate lines from train log."""
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    import re

    # Prefer evaluate_joint_leaf summary lines
    f1s = re.findall(
        r"patient_macro_f1[=:]([0-9.]+).*?patient_accuracy[=:]([0-9.]+).*?n_patients[=:]([0-9]+)",
        text,
    )
    losses = re.findall(r"val_loss[=:]([0-9.]+)", text)
    train_losses = re.findall(r"训练完成 - 损失:\s*([0-9.]+)", text)
    epochs = re.findall(r"Epoch\s+(\d+)\s+.*patient_macro_f1", text)
    best_f1 = None
    best_acc = None
    best_ep = None
    pairs = re.findall(
        r"Epoch\s+(\d+).*?patient_macro_f1[=:\s]+([0-9.]+).*?patient_accuracy[=:\s]+([0-9.]+)",
        text,
        flags=re.S,
    )
    if not pairs:
        # alternate: joint evaluate_joint_leaf line
        pairs = re.findall(
            r"Epoch\s+(\d+)\s+joint evaluate_joint_leaf val_loss=([0-9.]+) patient_macro_f1=([0-9.]+)",
            text,
        )
        parsed = []
        for ep, loss, f1 in pairs:
            parsed.append((int(ep), float(f1), None, float(loss)))
        pairs = parsed
    else:
        pairs = [(int(a), float(b), float(c), None) for a, b, c in pairs]

    history = []
    for item in pairs:
        if len(item) == 4:
            ep, f1, acc, loss = item
        else:
            continue
        history.append({"epoch": ep, "internal_val_patient_macro_f1": f1, "internal_val_patient_accuracy": acc, "internal_val_loss": loss})
        if best_f1 is None or f1 > best_f1:
            best_f1, best_acc, best_ep = f1, acc, ep
    return {
        "history": history,
        "best_epoch": best_ep,
        "internal_val_patient_macro_f1": best_f1,
        "internal_val_patient_accuracy": best_acc,
        "train_loss_last": float(train_losses[-1]) if train_losses else None,
        "internal_val_loss_last": float(losses[-1]) if losses else None,
    }


def evaluate_best_on_internal_val(kind: str, ckpt: Path, split_dir: Path, device: str = "cuda:0") -> Dict[str, Any]:
    """Offline re-eval best ckpt on internal_val only (not 94/test).

    Loader contract locked to Phase-2 train val (train.py load_data):
      - transforms: Resize+ToTensor (no ImageNet Normalize)
      - graph_rag: MockRAGRetriever (text-equivalent to None under current dataset)
      - batch_size=4, num_workers=0, custom_collate_fn
      - seed PHASE2_MODEL_INIT_SEED=42 immediately before setup_model (trainable-only
        ckpt omits LoRA/fusion; unseeded rebuilds → F1~0.10 / nondeterministic)
      - evaluate_joint_leaf(..., distributed_gather=False) on single GPU
    """
    if not ckpt.exists():
        return {"status": "missing_ckpt"}
    from mujic.evaluate_joint_leaf import (
        dataset_split_hash,
        evaluate_joint_leaf,
    )

    loader, _ds, _tok = build_phase2_internal_val_loader(
        Path(split_dir),
        batch_size=BATCH_SIZE,
        num_workers=OFFLINE_NUM_WORKERS,
    )
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    # Critical: seed AFTER loader/tokenizer (they may consume RNG) and BEFORE setup_model.
    seed_phase2_model_init(PHASE2_MODEL_INIT_SEED)
    model = _prepare_phase2_model(kind, dev)
    from mujic.checkpoint import load_joint_checkpoint

    blob, load_report = load_joint_checkpoint(model, ckpt, expected_kind=kind)
    if load_report["coverage"]["head_tensor_ratio"] != 1.0:
        raise RuntimeError("Phase-2 offline evaluator requires 100% experimental head coverage")
    model.eval()
    split_hash = dataset_split_hash(Path(split_dir))
    result = evaluate_joint_leaf(
        model,
        loader,
        dev,
        kind=kind,
        split_hash=split_hash,
        expected_split_hash=split_hash,
        enforce_expected_counts=False,
        distributed_gather=False,
    )
    metrics = result["metrics"]
    patient = result.get("patient") or {}
    recalls = {}
    # Rebuild recalls from slice_frame patient aggregation if available
    frame = result.get("slice_frame")
    if frame is not None and len(frame):
        from sklearn.metrics import recall_score

        y_list, p_list = [], []
        for pid, sub in frame.groupby("patient_id", sort=False):
            probs = sub[[f"prob_{i}" for i in range(5)]].mean().values
            y_list.append(int(sub["true_label"].iloc[0]))
            p_list.append(int(probs.argmax()))
        r = recall_score(y_list, p_list, labels=list(range(5)), average=None, zero_division=0)
        recalls = {LABEL_ORDER[i]: float(r[i]) for i in range(5)}
    return {
        "internal_val_patient_macro_f1": float(metrics.get("patient_macro_f1", 0)),
        "internal_val_patient_accuracy": float(metrics.get("patient_accuracy", 0)),
        "internal_val_loss": float(metrics.get("val_loss", 0)),
        "n_patients": int(metrics.get("n_patients", 0)),
        "per_class_recall": recalls,
        "best_epoch_stored": blob.get("epoch") if isinstance(blob, dict) else None,
        "global_step": blob.get("global_step") if isinstance(blob, dict) else None,
        "load_report": load_report,
        "patient_summary": {k: patient.get(k) for k in ("patient_macro_f1", "patient_accuracy", "n_patients") if k in patient},
        "slice_frame": frame,
        "patient": patient,
        "metrics": metrics,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"started_at_utc": _utc(), "status": "running"}

    # --- Protocol ---
    protocol_sha = verify_protocol()
    report["protocol_sha256"] = protocol_sha
    report["canonical_protocol"] = str(CANONICAL_PROTOCOL)

    # --- Split ---
    train_df, recs = load_train_records()
    split_meta = build_and_save_split(train_df, recs)
    report["split"] = {
        "split_hash": split_meta["split_hash"],
        "n_train_fit": split_meta["n_train_fit"],
        "n_internal_val": split_meta["n_internal_val"],
        "n_train_fit_slices": split_meta["n_train_fit_slices"],
        "n_internal_val_slices": split_meta["n_internal_val_slices"],
        "train_fit_class_dist": split_meta["train_fit_class_dist"],
        "internal_val_class_dist": split_meta["internal_val_class_dist"],
    }

    internal_ids = set(split_meta["train_fit_patient_ids"]) | set(split_meta["internal_val_patient_ids"])
    report["boundary"] = boundary_check_ids_only(internal_ids)
    report["model_loss"] = static_model_loss_checks()
    report["pathology_tests"] = run_pathology_unit_tests()

    # --- Dry-run ---
    dry = {}
    for kind in KINDS:
        dry[kind] = dry_run_kind(kind, Path(split_meta["split_dir"]), head_lr=3e-4)
    report["dry_run"] = dry

    # Write preflight before training
    env_summary = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available()
        else [],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip(),
        "protocol_sha256": protocol_sha,
    }
    report["environment"] = env_summary
    (OUT / "preflight_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    write_preflight_md(report)

    # --- LR matrix (equal budget) ---
    results = []
    for kind in KINDS:
        for head_lr in HEAD_LRS:
            cfg_path, run_id = write_run_config(kind, head_lr, split_meta, protocol_sha)
            print(f"==== TRAIN {run_id} ====", flush=True)
            row = launch_train(kind, head_lr, split_meta, run_id)
            row["config_path"] = str(cfg_path)
            row["config_hash"] = json.loads(cfg_path.read_text())["config_hash"]
            # Always attempt offline internal_val metrics if ckpt exists
            parsed = parse_metrics_from_log(Path(row["log_path"]))
            row.update({k: parsed.get(k) for k in (
                "best_epoch", "internal_val_patient_macro_f1", "internal_val_patient_accuracy",
                "train_loss_last", "internal_val_loss_last", "history",
            )})
            if row["checkpoint"]:
                try:
                    offline = evaluate_best_on_internal_val(
                        kind, Path(row["checkpoint"]), Path(split_meta["split_dir"])
                    )
                    row["offline_internal_val"] = offline
                    # Prefer offline metrics for selection
                    if offline.get("internal_val_patient_macro_f1") is not None:
                        row["internal_val_patient_macro_f1"] = offline["internal_val_patient_macro_f1"]
                        row["internal_val_patient_accuracy"] = offline.get("internal_val_patient_accuracy")
                        row["internal_val_loss"] = offline.get("internal_val_loss")
                        row["per_class_recall"] = offline.get("per_class_recall")
                        row["best_epoch"] = offline.get("best_epoch_stored", row.get("best_epoch"))
                        row["optimizer_steps"] = offline.get("global_step")
                except Exception as e:
                    row["offline_eval_error"] = repr(e)
                    if row["status"] == "ok":
                        row["status"] = "failed"
                        row["failure_reason"] = f"offline_eval: {e}"
            # save per-run history
            hist_path = OUT / "histories" / f"{run_id}.json"
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            hist_path.write_text(json.dumps(row, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
            results.append(row)
            print(json.dumps({"finished": run_id, "status": row["status"], "f1": row.get("internal_val_patient_macro_f1")}, ensure_ascii=False), flush=True)

    # Require all four completed with metrics for selection
    scores: Dict[float, Dict[str, float]] = {}
    for head_lr in HEAD_LRS:
        b0 = next(r for r in results if r["joint_leaf"] == "b0" and abs(r["head_lr"] - head_lr) < 1e-15)
        h1 = next(r for r in results if r["joint_leaf"] == "h1" and abs(r["head_lr"] - head_lr) < 1e-15)
        if b0["status"] != "ok" or h1["status"] != "ok":
            selection = {
                "status": "blocked",
                "reason": "one or more LR matrix runs failed; shared LR not selected",
                "b0": b0,
                "h1": h1,
            }
            (OUT / "shared_lr_selection.json").write_text(
                json.dumps(selection, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
            )
            write_results_csv(results)
            raise RuntimeError(f"LR matrix incomplete: b0={b0['status']} h1={h1['status']} lr={head_lr}")
        scores[head_lr] = {
            "b0": float(b0["internal_val_patient_macro_f1"]),
            "h1": float(h1["internal_val_patient_macro_f1"]),
        }
    pick = select_shared_head_lr(scores)
    selection = {
        "status": "selected_candidate_only",
        "rule": pick["rule"],
        "selected_head_lr": pick["head_lr"],
        "score": pick["score"],
        "scores": {str(k): v for k, v in scores.items()},
        "per_model_selection_forbidden": True,
        "next_step_forbidden_until_manual_confirm": [
            "three_seed_six_train",
            "development_validation_set_94_eval",
            "untouched_test",
            "H2-H6",
        ],
        "protocol_sha256": protocol_sha,
        "split_hash": split_meta["split_hash"],
        "stopped_at_utc": _utc(),
    }
    (OUT / "shared_lr_selection.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_results_csv(results)
    report["lr_matrix"] = results
    report["shared_lr_selection"] = selection
    report["finished_at_utc"] = _utc()
    report["status"] = "STOPPED_AFTER_SHARED_LR_SELECTION"
    (OUT / "preflight_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    write_preflight_md(report)
    print(json.dumps(selection, indent=2, ensure_ascii=False))


def write_results_csv(results: List[Dict[str, Any]]) -> None:
    rows = []
    for r in results:
        rows.append(
            {
                "run_id": r.get("run_id"),
                "head_type": r.get("head_type"),
                "head_lr": r.get("head_lr"),
                "feature_lr": r.get("feature_lr"),
                "fusion_lr": r.get("fusion_lr"),
                "seed": r.get("seed"),
                "split_hash": r.get("split_hash"),
                "config_hash": r.get("config_hash"),
                "best_epoch": r.get("best_epoch"),
                "optimizer_steps": r.get("optimizer_steps"),
                "train_loss": r.get("train_loss_last"),
                "internal_val_loss": r.get("internal_val_loss", r.get("internal_val_loss_last")),
                "internal_val_patient_macro_f1": r.get("internal_val_patient_macro_f1"),
                "internal_val_patient_accuracy": r.get("internal_val_patient_accuracy"),
                "recall_json": json.dumps(r.get("per_class_recall") or {}, ensure_ascii=False),
                "checkpoint_sha256": r.get("checkpoint_sha256"),
                "status": r.get("status"),
                "failure_reason": r.get("failure_reason"),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "internal_lr_matrix_results.csv", index=False)


def write_preflight_md(report: Dict[str, Any]) -> None:
    lines = [
        "# Phase 2 Preflight + Internal LR Matrix Report\n",
        f"- status: `{report.get('status')}`\n",
        f"- protocol SHA-256: `{report.get('protocol_sha256')}`\n",
        f"- started: {report.get('started_at_utc')}\n",
        "\n## Split\n",
        f"```json\n{json.dumps(report.get('split'), indent=2, ensure_ascii=False)}\n```\n",
        "\n## Boundary (IDs only)\n",
        f"```json\n{json.dumps(report.get('boundary'), indent=2, ensure_ascii=False)}\n```\n",
        "\n## Model/Loss\n",
        f"```json\n{json.dumps(report.get('model_loss'), indent=2, ensure_ascii=False)}\n```\n",
        "\n## Pathology tests\n",
        f"```json\n{json.dumps(report.get('pathology_tests'), indent=2, ensure_ascii=False)}\n```\n",
        "\n## Dry-run\n",
        f"```json\n{json.dumps(report.get('dry_run'), indent=2, ensure_ascii=False, default=str)[:4000]}\n```\n",
    ]
    if report.get("shared_lr_selection"):
        lines += [
            "\n## Shared LR selection (STOP)\n",
            f"```json\n{json.dumps(report['shared_lr_selection'], indent=2, ensure_ascii=False)}\n```\n",
            "\n**未启动**三 seed / 94 评估 / test / H2–H6。\n",
        ]
    (OUT / "preflight_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
