"""Main-protected PCGrad. Default off for pure leaf NLL (H1)."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import torch


def project_aux_onto_main(
    main_grads: Sequence[Optional[torch.Tensor]],
    aux_grads: Sequence[Optional[torch.Tensor]],
) -> List[Optional[torch.Tensor]]:
    """If <g_aux, g_main> < 0, replace g_aux with its projection onto the normal of g_main.

    Main grads are never modified.
    """
    dots = []
    main_sq = []
    for g_m, g_a in zip(main_grads, aux_grads):
        if g_m is None or g_a is None:
            continue
        dots.append(torch.sum(g_a * g_m))
        main_sq.append(torch.sum(g_m * g_m))
    if not dots:
        return list(aux_grads)
    total_dot = torch.stack(dots).sum()
    if total_dot >= 0:
        return list(aux_grads)
    denom = torch.stack(main_sq).sum().clamp_min(1e-12)
    scale = total_dot / denom
    out: List[Optional[torch.Tensor]] = []
    for g_m, g_a in zip(main_grads, aux_grads):
        if g_m is None or g_a is None:
            out.append(g_a)
        else:
            out.append(g_a - scale * g_m)
    return out


def pcgrad_enabled(config: dict) -> bool:
    return bool(config.get("enable_main_protected_pcgrad", False))
