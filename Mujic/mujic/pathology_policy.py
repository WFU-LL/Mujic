"""Formal pathology input policy for Phase 2 (B0/H1 identical).

Policy (paper-final):
- Missing → zero *feature* after encode + has_pathology=False (never torch.randn).
- Eval/dev-val/test with K>1 slides → encode each slide, then mean-pool features.
- sorted[0] / first-filename-only is FORBIDDEN as formal experiment input.
- Train may still sample one slide for augmentation; eval must not.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch

# Hard rule: formal Phase-2 / paper eval must not use lexicographic first slide only.
FORBID_SORTED_FIRST_AS_FORMAL_INPUT = True
FORMAL_MULTI_SLIDE_POLICY = "encode_each_then_mean_pool_features"


def missing_pathology_tensor(shape: Tuple[int, ...] = (3, 384, 384)) -> torch.Tensor:
    """Deterministic placeholder for absent pathology. Never randn."""
    return torch.zeros(*shape)


def parse_pathology_filenames(pathology_images_str: object) -> List[str]:
    if pathology_images_str is None:
        return []
    try:
        import pandas as pd

        if pd.isna(pathology_images_str):
            return []
    except Exception:
        pass
    text = str(pathology_images_str).strip()
    if not text:
        return []
    return [p.strip() for p in text.split(";") if p.strip()]


def select_pathology_filenames(
    filenames: Sequence[str],
    *,
    is_train: bool,
    rng=None,
    formal_eval: bool = True,
) -> List[str]:
    """Return filenames to load.

    - train: one random slide
    - eval/test (formal_eval=True): ALL filenames for feature mean-pool
    - formal_eval=False + sorted-first: explicitly forbidden when FORBID flag is on
    """
    names = [p.strip() for p in filenames if str(p).strip()]
    if not names:
        return []
    if is_train:
        if rng is None:
            import random

            return [random.choice(names)]
        return [rng.choice(names)]
    if not formal_eval:
        if FORBID_SORTED_FIRST_AS_FORMAL_INPUT:
            raise RuntimeError(
                "sorted[0]/first-only pathology is forbidden as formal Phase-2 input; "
                "use formal_eval=True (encode-all + mean-pool)."
            )
        return [sorted(names)[0]]
    return list(names)


def mean_pool_features(feats: Sequence[torch.Tensor]) -> torch.Tensor:
    if not feats:
        raise ValueError("mean_pool_features requires >=1 feature")
    stacked = torch.stack(feats, dim=0)
    return stacked.mean(dim=0)


def encode_slides_mean_pool(
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    slides: torch.Tensor,
) -> torch.Tensor:
    """Encode each slide then mean-pool.

    slides: [N, C, H, W] → feature [D]
    Order of slides must not change the mean (commutativity of mean).
    """
    if slides.dim() != 4:
        raise ValueError(f"encode_slides_mean_pool expects [N,C,H,W], got {tuple(slides.shape)}")
    n = int(slides.shape[0])
    if n == 0:
        raise ValueError("empty slides")
    if n == 1:
        out = encode_fn(slides)
        return out.reshape(-1) if out.dim() > 1 else out
    feats = []
    for i in range(n):
        feat = encode_fn(slides[i : i + 1])
        if feat.dim() > 1:
            feat = feat.reshape(feat.shape[0], -1)[0]
        feats.append(feat)
    return mean_pool_features(feats)


def encode_pathology_batch(
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    pathology_images: torch.Tensor,
    *,
    has_pathology: Optional[torch.Tensor] = None,
    n_slides: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Batch pathology encode with formal multi-slide mean-pool.

    Accepts:
      - [B, 3, H, W]           single-slide (train / legacy)
      - [B, N, 3, H, W]        multi-slide padded batch
    Returns features [B, D], with missing rows zeroed when has_pathology is False.
    """
    if pathology_images.dim() == 4:
        feats = encode_fn(pathology_images)
        if feats.dim() > 2:
            feats = feats.reshape(feats.shape[0], -1)
    elif pathology_images.dim() == 5:
        b, n, c, h, w = pathology_images.shape
        flat = pathology_images.reshape(b * n, c, h, w)
        all_feats = encode_fn(flat)
        if all_feats.dim() > 2:
            all_feats = all_feats.reshape(all_feats.shape[0], -1)
        d = all_feats.shape[-1]
        all_feats = all_feats.reshape(b, n, d)
        if n_slides is None:
            feats = all_feats.mean(dim=1)
        else:
            counts = n_slides.to(device=all_feats.device, dtype=torch.long).clamp(min=1)
            mask = torch.arange(n, device=all_feats.device).unsqueeze(0) < counts.unsqueeze(1)
            masked = all_feats * mask.unsqueeze(-1).to(dtype=all_feats.dtype)
            feats = masked.sum(dim=1) / counts.unsqueeze(1).to(dtype=all_feats.dtype)
    else:
        raise ValueError(
            f"pathology_images must be [B,3,H,W] or [B,N,3,H,W], got {tuple(pathology_images.shape)}"
        )

    if has_pathology is not None:
        feats, _ = pathology_batch_policy(has_pathology, feats)
    return feats


def pathology_batch_policy(
    has_pathology: torch.Tensor,
    pathology_features: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-out features when mask is False; return (features, mask float)."""
    if has_pathology.dtype != torch.bool:
        mask = has_pathology.bool()
    else:
        mask = has_pathology
    while mask.ndim < pathology_features.ndim:
        mask = mask.unsqueeze(-1)
    masked = torch.where(mask, pathology_features, torch.zeros_like(pathology_features))
    return masked, has_pathology.float().view(-1, 1)


def assert_formal_policy_forbids_sorted_first() -> None:
    """Guard used by Phase-2 preflight checks."""
    if not FORBID_SORTED_FIRST_AS_FORMAL_INPUT:
        raise AssertionError("FORBID_SORTED_FIRST_AS_FORMAL_INPUT must be True for Phase 2")
    if FORMAL_MULTI_SLIDE_POLICY != "encode_each_then_mean_pool_features":
        raise AssertionError("formal multi-slide policy must be encode-each + mean-pool")
