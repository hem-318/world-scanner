#!/usr/bin/env bash
# One-command LingBot-Map runner for macOS. Extra args pass through to demo.py.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/lingbot-map/.venv"
export PYTORCH_ENABLE_MPS_FALLBACK=1        # per-op CPU fallback for missing MPS kernels
export PYTHONPATH="$ROOT/demo-kit${PYTHONPATH:+:$PYTHONPATH}"
MODEL="${LINGBOT_MODEL:-$(ls "$ROOT"/models/lingbot-map/*.pt 2>/dev/null | head -1)}"
[ -n "$MODEL" ] || { echo "No checkpoint under $ROOT/models/lingbot-map (set LINGBOT_MODEL)"; exit 1; }
cd "$ROOT/lingbot-map"
exec "$VENV/bin/python" demo.py --model_path "$MODEL" "$@"
