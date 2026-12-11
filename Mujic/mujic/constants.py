"""Fixed schema for hierarchical-joint / direct-5class Phase-1."""

from __future__ import annotations

# Canonical arch / head types (must match freeze_meta and future checkpoints)
ARCH_H1 = "hierarchical_joint_v1"
ARCH_B0 = "direct_5class_v1"
HEAD_H1 = "hierarchical_joint"
HEAD_B0 = "direct_5class"

# Back-compat alias used by H1-only code paths
ARCH_VERSION = ARCH_H1

ARCH_BY_KIND = {"b0": ARCH_B0, "h1": ARCH_H1}
HEAD_BY_KIND = {"b0": HEAD_B0, "h1": HEAD_H1}

# 5-class leaf order (must match dataset labels 0..4)
LABEL_ORDER = (
    "negative",
    "EGFR19",
    "EGFR21",
    "EGFR19_TP53",
    "EGFR21_TP53",
)

# positive_joint_head softmax order = LABEL_ORDER[1:]
POSITIVE_JOINT_ORDER = LABEL_ORDER[1:]

PHASE1_RUNS = ("B0_direct_5class", "H1_hierarchical_leaf_nll")
DEFERRED_RUNS = (
    "H2_hierarchical_two_stage",
    "H3_hierarchical_pcgrad",
    "H4_hierarchical_patient_balanced",
    "H5_hierarchical_class_balanced",
    "H6_hierarchical_marginal_aux",
)

# Engineering tolerance (point estimate) is NOT statistical non-inferiority.
H1_STOP_RULE = {
    "metric": "patient_macro_f1",
    "split": "development_validation_set_94",
    "compare_to": "B0_direct_5class",
    "gate": "engineering_tolerance_gate",
    "min_delta": -0.02,
    "require_unit_tests": True,
    "statistical_noninferiority": {"bootstrap_ci95_lower_gt": -0.02},
    "statistical_superiority": {"bootstrap_ci95_lower_gt": 0.0},
}

ENABLE_MAIN_PROTECTED_PCGRAD_DEFAULT = False

# Smoke-train online metrics recorded under nondeterministic val pathology
INVALID_METRIC_TAG = "INVALID_NONDETERMINISTIC_VAL"

# Phase-2 data roles (locked vocabulary)
DATA_ROLE_TRAIN_INTERNAL_DEV = "training_internal_development_split"
DATA_ROLE_DEV_VALIDATION_94 = "development_validation_set_94"
DATA_ROLE_UNTOUCHED_TEST = "untouched_test"
PHASE2_STATUS = "DRAFT_NOT_EXECUTED"
PHASE2_SEEDS = (42, 3407, 2025)

# Paper naming (see README)
PAPER_MUJIC = "MuJIC"   # Multimodal Joint Instant Classification == B0 direct 5-class
PAPER_MUHIC = "MuHiC"   # Multimodal Hierarchical Conditional == H1 leaf-NLL
PAPER_LFCHD = "LFCHD"   # Leaf-First Consistent Hierarchical Decoding
KIND_BY_PAPER = {"mujic": "b0", "muhic": "h1"}
PAPER_BY_KIND = {"b0": PAPER_MUJIC, "h1": PAPER_MUHIC}
