#!/usr/bin/env python3
"""Apply LFCHD to a leaf-probability CSV (post-hoc; argmax unchanged)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mujic.lfchd import apply_lfchd_to_ensemble_csv


def main() -> None:
    ap = argparse.ArgumentParser(description="Leaf-First Consistent Hierarchical Decoding")
    ap.add_argument("--input", required=True, help="CSV with leaf probabilities")
    ap.add_argument("--output", required=True, help="Output CSV path")
    args = ap.parse_args()
    apply_lfchd_to_ensemble_csv(args.input, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
