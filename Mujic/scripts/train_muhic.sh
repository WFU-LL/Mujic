#!/usr/bin/env bash
# Train MuHiC (hierarchical conditional / H1 leaf NLL)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SEED="${SEED:-42}"
exec python train.py --joint_leaf h1 --seed "$SEED" "$@"
