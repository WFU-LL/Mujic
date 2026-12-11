"""Joint-leaf evaluation entry. Must not read legacy M2 CLI fields."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def run_joint_eval(args) -> None:
    from eval import load_model, prepare_dataloader
    from transformers import AutoTokenizer

    from config import config
    from mujic.evaluate_joint_leaf import (
        dataset_split_hash,
        evaluate_joint_leaf,
    )

    device = __import__("torch").device("cuda" if __import__("torch").cuda.is_available() else "cpu")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    kind = args.joint_leaf
    model = load_model(str(checkpoint), device, joint_leaf=kind)
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_CONFIG["qwen"]["model_name"],
        trust_remote_code=True,
    )
    dataloader, _ = prepare_dataloader(
        tokenizer,
        None,
        batch_size=args.batch_size,
        split=args.split,
        split_dir=args.split_dir,
    )
    split_dir = Path(args.split_dir) if args.split_dir else None
    if split_dir is None:
        raise ValueError("--split_dir required for joint eval fingerprint")
    split_hash = dataset_split_hash(split_dir)
    result = evaluate_joint_leaf(
        model,
        dataloader,
        device,
        kind=kind,
        split_hash=split_hash,
        expected_split_hash=split_hash,
        enforce_expected_counts=(args.split == "val"),
        distributed_gather=False,
    )
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / "predictions.csv"
    result["slice_frame"].to_csv(out, index=False)
    (save_dir / "metrics.json").write_text(
        __import__("json").dumps(result["metrics"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "joint eval wrote %s patient_macro_f1=%.4f n_patients=%s",
        out,
        result["metrics"]["patient_macro_f1"],
        result["metrics"]["n_patients"],
    )
