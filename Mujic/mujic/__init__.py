"""MuJIC / MuHiC / LFCHD — multimodal joint mutation classification.

Paper naming
------------
- **MuJIC**: direct 5-class head (code: B0 / DirectFiveClassHead).
- **MuHiC**: root + 4-way positive joint head with leaf NLL (code: H1 / HierarchicalJointHead).
- **LFCHD**: post-hoc leaf-first consistent hierarchical decoding (does not change argmax).
"""

from .constants import ARCH_VERSION, LABEL_ORDER, POSITIVE_JOINT_ORDER
from .heads import (
    DirectFiveClassHead,
    HierarchicalJointHead,
    MuHiCHead,
    MuJICHead,
)
from .lfchd import apply_lfchd_to_ensemble_csv, leaf_first_hierarchy

__all__ = [
    "ARCH_VERSION",
    "LABEL_ORDER",
    "POSITIVE_JOINT_ORDER",
    "DirectFiveClassHead",
    "HierarchicalJointHead",
    "MuJICHead",
    "MuHiCHead",
    "leaf_first_hierarchy",
    "apply_lfchd_to_ensemble_csv",
]

__version__ = "1.0.0"
