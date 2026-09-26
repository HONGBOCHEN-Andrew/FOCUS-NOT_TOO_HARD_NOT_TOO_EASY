#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${FOCUS_ASSETS:?Set FOCUS_ASSETS to an external asset JSON file}"
: "${FOCUS_OUT:?Set FOCUS_OUT to a new output root}"
for method in focus no-penalty random-penalty memory-reset; do
  "${PYTHON_BIN:-python3}" "$ROOT/scripts/train.py" --task "${1:-maze}" \
    --method "$method" --assets "$FOCUS_ASSETS" --output "$FOCUS_OUT/$method"
done
