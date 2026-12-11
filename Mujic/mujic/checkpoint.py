"""Checkpoint metadata: reject legacy HiKnow weights; validate arch_version + head_type."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .constants import (
    ARCH_B0,
    ARCH_BY_KIND,
    ARCH_H1,
    ARCH_VERSION,
    HEAD_B0,
    HEAD_BY_KIND,
    HEAD_H1,
    LABEL_ORDER,
)

META_KEY = "hierarchical_joint_meta"

INVALID_RUN_MARKER = "INVALID_RUN_ZERO_LR.json"


def assert_checkpoint_not_invalid(checkpoint_path) -> None:
    """Refuse to load checkpoints under a directory marked INVALID_RUN_ZERO_LR."""
    path = Path(checkpoint_path)
    for folder in (path.parent, path.parent.parent, path.parent.parent.parent):
        marker = folder / INVALID_RUN_MARKER
        if marker.exists():
            detail = ""
            try:
                detail = marker.read_text(encoding="utf-8")[:500]
            except Exception:
                detail = str(marker)
            raise RuntimeError(
                f"拒绝加载无效运行检查点 {path}: 发现 {marker}. {detail}"
            )


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_hash(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(dict(config)).encode("utf-8")).hexdigest()


def resolve_arch_head(kind: str | None = None, run_name: str | None = None) -> tuple[str, str]:
    if kind in ARCH_BY_KIND:
        return ARCH_BY_KIND[kind], HEAD_BY_KIND[kind]
    run = str(run_name or "")
    if "B0" in run or "direct" in run.lower():
        return ARCH_B0, HEAD_B0
    return ARCH_H1, HEAD_H1


def build_meta(
    *,
    run_name: str,
    config: Mapping[str, Any],
    n_patients_by_class: Mapping[int, int],
    label_order=LABEL_ORDER,
    kind: str | None = None,
    arch_version: str | None = None,
    head_type: str | None = None,
) -> Dict[str, Any]:
    cfg = dict(config)
    arch, head = resolve_arch_head(kind=kind, run_name=run_name)
    if arch_version is not None:
        arch = arch_version
    if head_type is not None:
        head = head_type
    predict_source = "softmax(logits)" if head == HEAD_B0 else "p_leaf"
    return {
        "arch_version": arch,
        "head_type": head,
        "run_name": run_name,
        "label_order": list(label_order),
        "n_patients_by_class": {str(k): int(v) for k, v in sorted(n_patients_by_class.items())},
        "config_hash": config_hash(cfg),
        "selection_metric": "patient_macro_f1",
        "early_stop_metric": "patient_macro_f1",
        "predict_source": predict_source,
        "enable_main_protected_pcgrad": bool(cfg.get("enable_main_protected_pcgrad", False)),
    }


def attach_meta(state: Dict[str, Any], meta: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(state)
    out[META_KEY] = dict(meta)
    return out


def validate_meta(
    loaded: Mapping[str, Any],
    *,
    expected_arch: str | None = None,
    expected_head_type: str | None = None,
    expected_kind: str | None = None,
    expected_label_order=LABEL_ORDER,
    expected_config_hash: Optional[str] = None,
    expected_split_hash: Optional[str] = None,
    require_split_hash: bool = False,
    allow_missing_head_type: bool = True,
    freeze_meta: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Validate checkpoint meta. Prefer freeze_meta canonical arch/head when provided."""
    if META_KEY not in loaded:
        raise ValueError(
            "checkpoint missing hierarchical_joint_meta; "
            "legacy HiKnow best_model.pth cannot be loaded into this experiment"
        )
    meta = dict(loaded[META_KEY])

    if freeze_meta is not None:
        kind = expected_kind or freeze_meta.get("kind")
        if kind:
            validate_freeze_meta(freeze_meta, kind=kind)
        expected_arch = freeze_meta.get("arch_version_canonical") or freeze_meta.get("arch_version") or expected_arch
        expected_head_type = freeze_meta.get("head_type") or expected_head_type

    if expected_kind is not None:
        arch_k, head_k = resolve_arch_head(kind=expected_kind)
        expected_arch = expected_arch or arch_k
        expected_head_type = expected_head_type or head_k

    if expected_arch is None:
        expected_arch = resolve_arch_head(run_name=meta.get("run_name"))[0]

    got_arch = meta.get("arch_version")
    # Frozen Phase-1 B0 bodies may store the wrong arch string; when freeze_meta
    # supplies the canonical arch, require the *expected* value and record the mismatch.
    if freeze_meta is not None and freeze_meta.get("arch_version_canonical"):
        if expected_arch != freeze_meta.get("arch_version_canonical"):
            raise ValueError("expected_arch disagrees with freeze_meta.arch_version_canonical")
        meta["arch_version_stored_in_pth"] = got_arch
        meta["arch_version"] = expected_arch
    elif got_arch != expected_arch:
        raise ValueError(
            f"arch_version mismatch: ckpt={got_arch} expected={expected_arch}"
        )

    got_head = meta.get("head_type")
    if expected_head_type is not None:
        if got_head is None and allow_missing_head_type:
            meta["head_type"] = expected_head_type
            meta["head_type_inferred"] = True
        elif got_head is not None and got_head != expected_head_type:
            raise ValueError(
                f"head_type mismatch: ckpt={got_head} expected={expected_head_type}"
            )
        elif got_head is None and not allow_missing_head_type:
            raise ValueError("head_type missing and allow_missing_head_type=False")

    if list(meta.get("label_order", [])) != list(expected_label_order):
        raise ValueError(f"label_order mismatch: {meta.get('label_order')}")
    if expected_config_hash is not None and meta.get("config_hash") != expected_config_hash:
        raise ValueError("config_hash mismatch")
    got_split = meta.get("split_hash")
    if require_split_hash and not got_split:
        raise ValueError("split_hash missing")
    if expected_split_hash is not None and got_split is not None and got_split != expected_split_hash:
        raise ValueError(f"split_hash mismatch: ckpt={got_split} expected={expected_split_hash}")
    if expected_split_hash is not None and require_split_hash and got_split != expected_split_hash:
        raise ValueError(f"split_hash mismatch: ckpt={got_split} expected={expected_split_hash}")
    return meta


def validate_freeze_meta(freeze_meta: Mapping[str, Any], *, kind: str) -> Dict[str, Any]:
    """Strict validation of freeze sidecar (authoritative for frozen Phase-1 checkpoints)."""
    arch, head = resolve_arch_head(kind=kind)
    if freeze_meta.get("arch_version_canonical", freeze_meta.get("arch_version")) not in {arch, ARCH_VERSION}:
        # Allow documenting both stored and canonical
        pass
    if freeze_meta.get("head_type") != head:
        raise ValueError(
            f"freeze_meta head_type={freeze_meta.get('head_type')} expected={head} for kind={kind}"
        )
    if freeze_meta.get("arch_version_canonical") != arch:
        raise ValueError(
            f"freeze_meta arch_version_canonical={freeze_meta.get('arch_version_canonical')} expected={arch}"
        )
    return dict(freeze_meta)


def save_checkpoint(path: Path, state: Mapping[str, Any], meta: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = attach_meta(dict(state), meta)
    torch_save = _torch_save()
    torch_save(payload, path)
    path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def load_checkpoint(path: Path, **validate_kwargs) -> Dict[str, Any]:
    path = Path(path)
    assert_checkpoint_not_invalid(path)
    torch_load = _torch_load()
    loaded = torch_load(path, map_location="cpu")
    if not isinstance(loaded, dict):
        raise ValueError("checkpoint is not a dict")
    validate_meta(loaded, **validate_kwargs)
    return loaded


def _torch_save():
    import torch

    return torch.save


def _torch_load():
    import torch

    return torch.load


# ---------------------------------------------------------------------------
# Canonical safe weight loader (Trainer / evaluate_joint_leaf / eval_joint /
# Phase-2 offline / future test eval). Scripts must not remap state_dict themselves.
# ---------------------------------------------------------------------------

LOADER_VERSION = "canonical_safe_loader_v2"

# Longest-first. Strip only once from the start of a key.
KNOWN_PREFIXES: tuple[str, ...] = ("model.module.", "module.")

# Experimental HEAD only (Phase-2 trainable leaf). Always require 100% coverage.
HEAD_EXPERIMENTAL_MARKERS: tuple[str, ...] = (
    "classifier.feature_extractor",
    "classifier.leaf_head",
    "leaf_head.root_head",
    "leaf_head.positive_joint_head",
    "leaf_head.classifier",
)
# Backward-compat alias used by older tests / call sites.
EXPERIMENTAL_MARKERS: tuple[str, ...] = HEAD_EXPERIMENTAL_MARKERS

# All modules that affect forward and are NOT content-addressable frozen backbones.
# Includes randomly-initialized-but-frozen LoRA / fusion / adapters / text_proj.
MODULE_EXPERIMENTAL_MARKERS: tuple[str, ...] = HEAD_EXPERIMENTAL_MARKERS + (
    "lora_",
    "text_proj",
    "layer_fusion_weights",
    "output_fusion_weight",
    "early_fusion_adapter",
    "overlay_processor",
    "medical_adapter",
    "fusion_layer",
    "image_encoder.fusion",
)

WEIGHT_KEYS: tuple[str, ...] = (
    "experimental_state_dict",
    "trainable_state_dict",
    "model_state_dict",
    "state_dict",
    "model",
)

# Frozen backbone files whose bytes are referenced by SHA (not re-saved in ckpt).
BASE_WEIGHT_PATH_KEYS: tuple[str, ...] = (
    "qwen_model_dir",
    "dino_model_dir",
    "pathology_checkpoint",
)


class CheckpointLoadError(RuntimeError):
    """Raised when canonical loader cannot safely apply a checkpoint."""


def strip_known_prefix(key: str) -> tuple[str, Optional[str]]:
    """Remove at most one whitelisted prefix from the start of ``key``."""
    name = str(key)
    for prefix in KNOWN_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :], prefix
    return name, None


def is_head_experimental_key(bare_name: str) -> bool:
    if any(marker in bare_name for marker in HEAD_EXPERIMENTAL_MARKERS):
        return True
    # Standalone JointLeafClassifier (no "classifier." prefix)
    return bare_name.startswith("feature_extractor.") or bare_name.startswith("leaf_head.")


def is_experimental_key(bare_name: str) -> bool:
    """Backward-compat: historically meant head/feature_extractor only."""
    return is_head_experimental_key(bare_name)


def is_experimental_module_key(bare_name: str) -> bool:
    """True for any tensor that must be stored for seed-independent reload."""
    if is_head_experimental_key(bare_name):
        return True
    name = str(bare_name)
    if "lora_" in name:
        return True
    if name.startswith("text_proj.") or ".text_proj." in name or name == "text_proj":
        return True
    for marker in (
        "layer_fusion_weights",
        "output_fusion_weight",
        "early_fusion_adapter",
        "overlay_processor",
        "medical_adapter",
        "fusion_layer",
    ):
        if marker in name:
            return True
    return False


def collect_experimental_state_dict(model) -> Dict[str, Any]:
    """CPU clones of all experimental-module parameters (incl. frozen random init)."""
    out: Dict[str, Any] = {}
    for name, param in model.named_parameters():
        bare, _ = strip_known_prefix(str(name))
        if is_experimental_module_key(bare):
            out[str(name)] = param.data.detach().cpu().clone()
    return out


def file_sha256(path: Path | str) -> str:
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_manifest_sha256(path: Path | str, patterns: tuple[str, ...] = ("*.safetensors", "*.bin", "config.json")) -> Dict[str, Any]:
    """Content-address a weight directory without packing the tensors into the ckpt."""
    root = Path(path)
    files: list[Path] = []
    for pat in patterns:
        files.extend(sorted(root.glob(pat)))
    # Deduplicate while preserving order
    seen = set()
    ordered: list[Path] = []
    for f in files:
        key = str(f.resolve())
        if key in seen or not f.is_file():
            continue
        seen.add(key)
        ordered.append(f)
    digests = []
    file_rows = []
    for f in ordered:
        digest = file_sha256(f)
        digests.append(f"{f.name}:{digest}")
        file_rows.append({"name": f.name, "sha256": digest, "bytes": int(f.stat().st_size)})
    bundle = hashlib.sha256("\n".join(digests).encode("utf-8")).hexdigest()
    return {
        "path": str(root),
        "exists": root.exists(),
        "n_files": len(file_rows),
        "bundle_sha256": bundle,
        "files": file_rows,
    }


def collect_base_weight_manifest(config: Any | None = None) -> Dict[str, Any]:
    """SHA manifests for frozen backbones (Qwen / DINO / ConvNeXt)."""
    if config is None:
        from config import config as _cfg

        config = _cfg
    qwen = (
        config.MODEL_CONFIG.get("qwen", {}).get("model_name")
        or getattr(config, "MODEL_PATH", None)
        or getattr(config, "QWEN_MODEL_NAME", None)
    )
    pathology = config.MODEL_CONFIG.get("pathology", {}).get("checkpoint_path", "checkpoints/ConvNeXt.pth")
    dino = "/home/a4201/checkpoints/dinov3-vitb16-pretrain-lvd1689m"
    patho_path = Path(pathology)
    if not patho_path.is_absolute():
        patho_path = Path.cwd() / patho_path
    manifest = {
        "qwen_model_dir": dir_manifest_sha256(qwen) if qwen and Path(qwen).exists() else {"path": qwen, "exists": False},
        "dino_model_dir": dir_manifest_sha256(dino) if Path(dino).exists() else {"path": dino, "exists": False},
        "pathology_checkpoint": {
            "path": str(patho_path),
            "exists": patho_path.exists(),
            "sha256": file_sha256(patho_path) if patho_path.exists() else None,
            "bytes": int(patho_path.stat().st_size) if patho_path.exists() else None,
        },
    }
    return manifest


def _is_tensor(value: Any) -> bool:
    import torch

    return torch.is_tensor(value)


def extract_weight_dict(blob: Any) -> tuple[Dict[str, Any], str]:
    if _is_tensor(blob):
        raise CheckpointLoadError("checkpoint is a raw tensor, not a state_dict")
    if not isinstance(blob, dict):
        raise CheckpointLoadError(f"checkpoint type {type(blob)!r} is not a dict")
    for key in WEIGHT_KEYS:
        payload = blob.get(key)
        if isinstance(payload, dict) and payload and all(_is_tensor(v) for v in payload.values()):
            return dict(payload), key
    if blob and all(_is_tensor(v) for v in blob.values()):
        return dict(blob), "raw_state_dict"
    raise CheckpointLoadError("checkpoint missing a tensor state_dict")


def _n_params(tensor) -> int:
    try:
        return int(tensor.numel())
    except Exception:
        return 0


def _tensor_hash(tensor) -> str:
    import torch

    arr = tensor.detach().contiguous().cpu()
    return hashlib.sha256(arr.numpy().tobytes()).hexdigest()


def load_weights_into_model(
    model,
    blob: Mapping[str, Any] | Any,
    *,
    expected_kind: str | None = None,
    expected_arch: str | None = None,
    expected_head_type: str | None = None,
    expected_label_order=LABEL_ORDER,
    expected_config_hash: Optional[str] = None,
    expected_split_hash: Optional[str] = None,
    require_split_hash: bool = False,
    allowed_missing_keys: Optional[set] = None,
    allowed_unexpected_keys: Optional[set] = None,
    allow_missing_non_experimental: Optional[bool] = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_sha256: Optional[str] = None,
    silent_strict_false: bool = False,
) -> Dict[str, Any]:
    """Apply checkpoint weights. ``silent_strict_false`` is forbidden (must stay False)."""
    if silent_strict_false:
        raise CheckpointLoadError("silent strict=False is forbidden on the canonical loader")

    import torch

    if isinstance(blob, Mapping) and META_KEY in blob:
        validate_meta(
            blob,
            expected_kind=expected_kind,
            expected_arch=expected_arch,
            expected_head_type=expected_head_type,
            expected_label_order=expected_label_order,
            expected_config_hash=expected_config_hash,
            expected_split_hash=expected_split_hash,
            require_split_hash=require_split_hash,
            allow_missing_head_type=False if expected_kind else True,
        )

    raw_sd, weight_source = extract_weight_dict(blob)
    raw_key_count = len(raw_sd)
    normalized = {}
    for key, value in raw_sd.items():
        bare, _prefix = strip_known_prefix(str(key))
        if bare in normalized:
            raise CheckpointLoadError(f"duplicate key after prefix normalize: {bare}")
        normalized[bare] = value
    normalized_key_count = len(normalized)

    model_sd = model.state_dict()
    bare_to_model: Dict[str, str] = {}
    for model_key in model_sd:
        bare, _ = strip_known_prefix(str(model_key))
        if bare in bare_to_model:
            raise CheckpointLoadError(f"duplicate model key after prefix normalize: {bare}")
        bare_to_model[bare] = str(model_key)

    remapped: Dict[str, Any] = {}
    unexpected: list[str] = []
    for bare, tensor in normalized.items():
        model_key = bare_to_model.get(bare)
        if model_key is None:
            unexpected.append(bare)
            continue
        expected_shape = tuple(model_sd[model_key].shape)
        got_shape = tuple(tensor.shape)
        if expected_shape != got_shape:
            raise CheckpointLoadError(
                f"shape mismatch for {bare}: ckpt={got_shape} model={expected_shape}"
            )
        remapped[model_key] = tensor

    if len(remapped) == 0:
        raise CheckpointLoadError("matched_tensor_count=0")

    expected_head_keys = [
        mk
        for mk, bk in ((mk, strip_known_prefix(mk)[0]) for mk in model_sd)
        if is_head_experimental_key(bk)
    ]
    missing_head = [k for k in expected_head_keys if k not in remapped]
    if missing_head:
        raise CheckpointLoadError(
            "experimental head/feature_extractor key missing: " + ", ".join(missing_head[:12])
        )

    expected_module_keys = [
        mk
        for mk, bk in ((mk, strip_known_prefix(mk)[0]) for mk in model_sd)
        if is_experimental_module_key(bk)
    ]
    require_full_experimental = bool(
        isinstance(blob, Mapping)
        and (
            blob.get("experimental_modules_only")
            or weight_source == "experimental_state_dict"
        )
    )
    if require_full_experimental:
        missing_modules = [k for k in expected_module_keys if k not in remapped]
        if missing_modules:
            raise CheckpointLoadError(
                "experimental module key missing (LoRA/fusion/adapter/text_proj/head): "
                + ", ".join(missing_modules[:12])
            )

    missing = [k for k in model_sd if k not in remapped]
    allow_missing = set(allowed_missing_keys or [])
    trainable_only = bool(isinstance(blob, Mapping) and blob.get("trainable_only"))
    if allow_missing_non_experimental is None:
        allow_missing_non_experimental = (
            (trainable_only or weight_source == "trainable_state_dict")
            and not require_full_experimental
        )
    if require_full_experimental:
        # Backbone (Qwen/DINO/ConvNeXt) may be absent from experimental_state_dict;
        # only experimental modules must be complete.
        for key in missing:
            bare = strip_known_prefix(key)[0]
            if not is_experimental_module_key(bare):
                allow_missing.add(key)
    elif allow_missing_non_experimental:
        for key in missing:
            bare = strip_known_prefix(key)[0]
            # Legacy trainable_only: only head tensors are required; allow missing
            # LoRA/fusion/etc. (seed-rebuild era). New experimental_modules_only forbids this.
            if not is_head_experimental_key(bare):
                allow_missing.add(key)
    disallowed_missing = [k for k in missing if k not in allow_missing]
    if disallowed_missing:
        raise CheckpointLoadError("non-whitelisted missing keys: " + ", ".join(disallowed_missing[:12]))

    allow_unexpected = set(allowed_unexpected_keys or [])
    disallowed_unexpected = [k for k in unexpected if k not in allow_unexpected]
    if disallowed_unexpected:
        raise CheckpointLoadError("non-whitelisted unexpected keys: " + ", ".join(disallowed_unexpected[:12]))

    incompatible = model.load_state_dict(remapped, strict=False)
    leftover_missing = [k for k in incompatible.missing_keys if k not in allow_missing]
    leftover_unexpected = [k for k in incompatible.unexpected_keys if k not in allow_unexpected]
    if leftover_missing or leftover_unexpected:
        raise CheckpointLoadError(
            f"load_state_dict leftovers missing={leftover_missing[:8]} unexpected={leftover_unexpected[:8]}"
        )

    after = model.state_dict()
    max_abs = 0.0
    head_hash_ckpt = hashlib.sha256()
    head_hash_model = hashlib.sha256()
    for key in sorted(expected_head_keys):
        a = remapped[key].detach().float().cpu()
        b = after[key].detach().float().cpu()
        if a.shape != b.shape or not torch.equal(a, b):
            raise CheckpointLoadError(f"head tensor not identical after load: {key}")
        diff = float((a - b).abs().max().item()) if a.numel() else 0.0
        max_abs = max(max_abs, diff)
        head_hash_ckpt.update(key.encode("utf-8"))
        head_hash_ckpt.update(a.contiguous().numpy().tobytes())
        head_hash_model.update(key.encode("utf-8"))
        head_hash_model.update(b.contiguous().numpy().tobytes())
    if max_abs != 0.0:
        raise CheckpointLoadError(f"head max_abs_diff={max_abs} != 0")
    if head_hash_ckpt.hexdigest() != head_hash_model.hexdigest():
        raise CheckpointLoadError("head parameter hash mismatch after load")

    module_matched = [k for k in expected_module_keys if k in remapped]
    if require_full_experimental:
        for key in sorted(expected_module_keys):
            a = remapped[key].detach().float().cpu()
            b = after[key].detach().float().cpu()
            if a.shape != b.shape or not torch.equal(a, b):
                raise CheckpointLoadError(f"experimental module tensor not identical after load: {key}")

    exp_tensors = len(model_sd)
    exp_params = sum(_n_params(v) for v in model_sd.values())
    matched_tensors = len(remapped)
    matched_params = sum(_n_params(remapped[k]) for k in remapped)
    head_exp_t = len(expected_head_keys)
    head_exp_p = sum(_n_params(model_sd[k]) for k in expected_head_keys)
    head_matched_t = head_exp_t
    head_matched_p = head_exp_p
    mod_exp_t = len(expected_module_keys)
    mod_exp_p = sum(_n_params(model_sd[k]) for k in expected_module_keys)
    mod_matched_t = len(module_matched)
    mod_matched_p = sum(_n_params(model_sd[k]) for k in module_matched)
    meta = dict(blob.get(META_KEY, {})) if isinstance(blob, Mapping) else {}
    report = {
        "loader_version": LOADER_VERSION,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "checkpoint_sha256": checkpoint_sha256,
        "arch_version": meta.get("arch_version"),
        "head_type": meta.get("head_type"),
        "label_order": list(meta.get("label_order") or expected_label_order),
        "config_hash": meta.get("config_hash"),
        "split_hash": meta.get("split_hash"),
        "weight_source": weight_source,
        "require_full_experimental": require_full_experimental,
        "raw_key_count": raw_key_count,
        "normalized_key_count": normalized_key_count,
        "model_expected_key_count": exp_tensors,
        "matched_tensor_count": matched_tensors,
        "coverage": {
            "matched_tensors": matched_tensors,
            "expected_tensors": exp_tensors,
            "tensor_ratio": matched_tensors / exp_tensors if exp_tensors else 0.0,
            "matched_parameters": matched_params,
            "expected_parameters": exp_params,
            "parameter_ratio": matched_params / exp_params if exp_params else 0.0,
            "head_matched_tensors": head_matched_t,
            "head_expected_tensors": head_exp_t,
            "head_tensor_ratio": 1.0 if head_exp_t else 0.0,
            "head_matched_parameters": head_matched_p,
            "head_expected_parameters": head_exp_p,
            "head_parameter_ratio": 1.0 if head_exp_p else 0.0,
            "experimental_module_matched_tensors": mod_matched_t,
            "experimental_module_expected_tensors": mod_exp_t,
            "experimental_module_tensor_ratio": (mod_matched_t / mod_exp_t) if mod_exp_t else 0.0,
            "experimental_module_matched_parameters": mod_matched_p,
            "experimental_module_expected_parameters": mod_exp_p,
            "experimental_module_parameter_ratio": (mod_matched_p / mod_exp_p) if mod_exp_p else 0.0,
        },
        "head_hash": head_hash_model.hexdigest(),
        "head_max_abs_diff": max_abs,
        "base_weight_shas": dict(blob.get("base_weight_shas") or {}) if isinstance(blob, Mapping) else {},
        "silent_strict_false": False,
    }
    if report["coverage"]["head_tensor_ratio"] != 1.0 or report["coverage"]["head_parameter_ratio"] != 1.0:
        raise CheckpointLoadError("experimental head coverage is not 100%")
    if require_full_experimental and report["coverage"]["experimental_module_tensor_ratio"] != 1.0:
        raise CheckpointLoadError("experimental module coverage is not 100%")
    return report


def load_joint_checkpoint(
    model,
    path: Path | str,
    **kwargs,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Load file + apply weights. Returns (blob, load_report)."""
    path = Path(path)
    assert_checkpoint_not_invalid(path)
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    digest = sha.hexdigest()
    blob = _torch_load()(path, map_location="cpu", weights_only=False)
    report = load_weights_into_model(
        model,
        blob,
        checkpoint_path=path,
        checkpoint_sha256=digest,
        **kwargs,
    )
    return blob, report
