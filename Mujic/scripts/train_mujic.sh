#!/usr/bin/env bash
# Train MuJIC (direct 5-class / B0)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SEED="${SEED:-42}"
exec python train.py --joint_leaf b0 --seed "$SEED" "$@"
