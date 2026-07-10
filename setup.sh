#!/usr/bin/env bash
# World Scanner — one-command setup for Apple Silicon Macs.
# Installs toolchain, clones + patches LingBot-Map, builds the Python env,
# downloads the model (4.6 GB, sha256-verified), and vendors the viewer JS.
# Idempotent: safe to re-run; finished steps are skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

UPSTREAM_COMMIT=78e9f6cec8f727615512f75bc41b06ea474dfeb6   # tested against this
MODEL_SHA256=ee665103348e07e6b826d529b8e61de8f413d5432a4f2e84970d6c8fd2e1cd72

step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }

step "Homebrew toolchain (uv, ffmpeg, cmake)"
command -v brew >/dev/null || { echo "Install Homebrew first: https://brew.sh"; exit 1; }
brew list uv >/dev/null 2>&1 || brew install uv
brew list ffmpeg >/dev/null 2>&1 || brew install ffmpeg
brew list cmake >/dev/null 2>&1 || brew install cmake

step "Clone LingBot-Map @ ${UPSTREAM_COMMIT:0:8} + apply macOS patch"
if [ ! -d lingbot-map ]; then
  git clone https://github.com/Robbyant/lingbot-map.git
  git -C lingbot-map checkout -b mac-support "$UPSTREAM_COMMIT"
  git -C lingbot-map am "$ROOT/demo-kit/patches/lingbot-map-mac-support.patch"
else
  echo "lingbot-map/ exists — skipping clone/patch"
fi

step "Python 3.10 venv + dependencies"
uv python install 3.10
cd lingbot-map
[ -d .venv ] || uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.8.0 torchvision==0.23.0
uv pip install --python .venv/bin/python -e ".[demo]"
uv pip install --python .venv/bin/python -r "$ROOT/demo-kit/requirements.txt"
echo ".venv/" >> .git/info/exclude
cd "$ROOT"

step "Model checkpoint (4.6 GB — resumes if interrupted)"
mkdir -p models/lingbot-map
M=models/lingbot-map/lingbot-map.pt
if ! echo "$MODEL_SHA256  $M" | shasum -a 256 -c - >/dev/null 2>&1; then
  curl -fL -C - --retry 8 --retry-delay 3 --speed-limit 10000 --speed-time 60 \
    -o "$M" "https://huggingface.co/robbyant/lingbot-map/resolve/main/lingbot-map.pt"
  echo "$MODEL_SHA256  $M" | shasum -a 256 -c -
fi

step "Viewer JS (three.js + GaussianSplats3D + OrbitControls)"
V=demo-kit/splat_viewer/vendor; mkdir -p "$V"
[ -f "$V/three.module.js" ] || curl -fsL -o "$V/three.module.js" \
  https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js
[ -f "$V/gaussian-splats-3d.module.js" ] || curl -fsL -o "$V/gaussian-splats-3d.module.js" \
  https://cdn.jsdelivr.net/npm/@mkkellogg/gaussian-splats-3d@0.4.7/build/gaussian-splats-3d.module.js
[ -f "$V/OrbitControls.js" ] || curl -fsL -o "$V/OrbitControls.js" \
  https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js

step "Smoke check"
lingbot-map/.venv/bin/python -m pytest demo-kit/tests -q
chmod +x demo-kit/run_demo.sh demo-kit/run_dashboard.sh

step "Done"
echo "Start the dashboard:   demo-kit/run_dashboard.sh   →  http://localhost:8100"
echo "Optional (hours, or install Xcode for Metal): build OpenSplat — see demo-kit/README-mac.md"
