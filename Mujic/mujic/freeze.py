"""Stage freeze lists. Used by H2 later; H1 may optionally freeze encoders."""

from __future__ import annotations

from typing import Iterable, List, Sequence

# Modality backbones (frozen in Stage A)
BACKBONE_NAME_SUBSTRINGS = (
    "text_encoder",
    "vision",
    "image_encoder",
    "visual_encoder",
    "pathology_encoder",
    "convnext",
    "dino",
)

# Fusion tail + classifier stem (trainable in Stage A)
STAGE_A_TRAINABLE_SUBSTRINGS = (
    "image_proj",
    "text_proj",
    "clinical_proj",
    "knowledge_proj",
    "pathology_proj",
    "pathology_attention",
    "knowledge_gate",
    "fusion_layer",
    "cross_attention",
    "feature_extractor",
    "root_head",
    "positive_joint_head",
    "classifier",  # B0 flat head
)


def named_trainable(parameter_names: Iterable[str], trainable_substrings: Sequence[str]) -> List[str]:
    keys = []
    for name in parameter_names:
        if any(s in name for s in trainable_substrings):
            keys.append(name)
    return keys


def apply_stage_a_freeze(model) -> List[str]:
    """Freeze all params, then unfreeze fusion tail + heads."""
    for _, p in model.named_parameters():
        p.requires_grad = False
    trained = []
    for name, p in model.named_parameters():
        if any(s in name for s in BACKBONE_NAME_SUBSTRINGS):
            continue
        if any(s in name for s in STAGE_A_TRAINABLE_SUBSTRINGS):
            p.requires_grad = True
            trained.append(name)
    return trained


def apply_stage_b_unfreeze_fusion(model) -> List[str]:
    """Keep backbones frozen; train fusion + heads (H2 Stage B)."""
    return apply_stage_a_freeze(model)
