"""Eval-time guarantees: hierarchical runs must not expose a Final bypass.

Phase-2 gates live in phase2_protocol_checks; re-exported here for back-compat.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from .decode import assert_leaf_probs_normalized
from .phase2_protocol_checks import (  # noqa: F401
    engineering_tolerance_gate,
    engineering_non_inferiority_gate,
    h1_gate_pass,
    statistical_noninferiority_gate,
    statistical_superiority_gate,
    superiority_claim_gate,
)


FORBIDDEN_KEYS = ("final_logits", "final_probs", "final_classifier")


def assert_no_final_bypass(module: Any, outputs: Mapping[str, torch.Tensor]) -> None:
    if hasattr(module, "final_classifier"):
        raise AssertionError("hierarchical eval found final_classifier; bypass is forbidden")
    for key in FORBIDDEN_KEYS:
        if key in outputs:
            raise AssertionError(f"hierarchical outputs contain forbidden key {key}")
    if "log_p_leaf" not in outputs:
        raise AssertionError("hierarchical outputs missing log_p_leaf")
    pred = outputs["pred"]
    from_log = outputs["log_p_leaf"].argmax(dim=-1)
    if not torch.equal(pred, from_log):
        raise AssertionError("pred is not argmax(log_p_leaf)")
    p = outputs.get("p_leaf", outputs["log_p_leaf"].exp())
    assert_leaf_probs_normalized(p)
