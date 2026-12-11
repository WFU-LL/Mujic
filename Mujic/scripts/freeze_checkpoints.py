#!/usr/bin/env python3
"""Freeze joint-leaf smoke best checkpoints. Prevents overwrite by training saves."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch

from mujic.checkpoint import META_KEY
from mujic.constants import ARCH_VERSION, LABEL_ORDER
from mujic.evaluate_joint_leaf import dataset_split_hash

FREEZE_DIR = ROOT / "mujic/gate_runs/frozen_checkpoints"
SPLIT_DIR = ROOT / "examples/splits/seed_42"

CHECKPOINTS = {
    "h1": ROOT / "models/part4_seed42_h1_leaf_smoke3/sft/best_model.pth",
    "b0": ROOT / "models/part4_seed42_b0_direct_smoke3/sft/best_model.pth",
}


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def freeze_one(kind: str, src: Path) -> dict:
    if not src.exists():
        raise FileNotFoundError(src)
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    dest = FREEZE_DIR / f"{kind}_best_model.pth"
    if not dest.exists() or dest.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dest)
    digest = sha256_file(dest)
    # Also pin original path to read-only
    mode = src.stat().st_mode
    os.chmod(src, mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)
    os.chmod(dest, mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH)

    blob = torch.load(dest, map_location="cpu", weights_only=False)
    meta = blob.get(META_KEY) or {}
    marker = src.parent.parent / "FROZEN_CHECKPOINT.json"
    record = {
        "kind": kind,
        "absolute_path": str(src.resolve()),
        "frozen_copy": str(dest.resolve()),
        "size_bytes": int(src.stat().st_size),
        "sha256": digest,
        "mtime_utc": datetime.fromtimestamp(src.stat().st_mtime, tz=timezone.utc).isoformat(),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "epoch": blob.get("epoch"),
        "global_step": blob.get("global_step"),
        "val_loss": blob.get("val_loss"),
        "arch_version": meta.get("arch_version", ARCH_VERSION),
        "config_hash": meta.get("config_hash"),
        "label_order": meta.get("label_order", list(LABEL_ORDER)),
        "split_hash": dataset_split_hash(SPLIT_DIR),
        "selection_metric": meta.get("selection_metric"),
        "metrics_snapshot": {
            k: blob.get("metrics", {}).get(k)
            for k in (
                "macro_f1",
                "patient_accuracy",
                "slice_macro_f1",
                "auc",
                "n_patients",
            )
        },
        "overwrite_forbidden": True,
    }
    marker.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (FREEZE_DIR / f"{kind}_freeze_meta.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return record


def assert_not_frozen_overwrite(path) -> None:
    """Call from Trainer.save_checkpoint before writing best_model.pth."""
    p = Path(path)
    for folder in (p.parent, p.parent.parent):
        marker = folder / "FROZEN_CHECKPOINT.json"
        if marker.exists():
            raise RuntimeError(
                f"拒绝覆盖已冻结 checkpoint: {p} (marker={marker}). "
                "评估对账期间禁止训练写入。"
            )


def main() -> None:
    out = {}
    for kind, src in CHECKPOINTS.items():
        out[kind] = freeze_one(kind, src)
        print(json.dumps(out[kind], indent=2, ensure_ascii=False))
    summary = FREEZE_DIR / "freeze_summary.json"
    summary.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", summary)


if __name__ == "__main__":
    main()
