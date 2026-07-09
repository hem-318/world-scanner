#!/usr/bin/env bash
# World Scanner dashboard: http://localhost:8100
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONPATH="$ROOT/demo-kit${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT/demo-kit"
exec "$ROOT/lingbot-map/.venv/bin/python" -m uvicorn dashboard.app:app \
  --host 127.0.0.1 --port "${PORT:-8100}" --log-level warning
