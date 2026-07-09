# LingBot-Map on macOS — Demo, Gaussian Splats, and MCP Server (Design)

Date: 2026-07-07
Status: Approved scope — Phases A + B + C, local Mac execution
Owner: Rachel (user) + Claude (implementation)

## 1. Overview

Get [LingBot-Map](https://github.com/Robbyant/lingbot-map) — a feed-forward streaming 3D
reconstruction model (paper: [arXiv 2604.14141](https://arxiv.org/abs/2604.14141)) — running
locally on the user's MacBook (Apple M1 Pro, 16 GB RAM, macOS 27, no NVIDIA GPU), then extend
it into a Gaussian-splat pipeline and wrap the whole thing in an MCP server so Claude can drive
reconstruction and rendering conversationally.

LingBot-Map takes a video / image sequence and outputs, per frame, a camera pose and a dense
depth map (with confidence). Unprojecting depth through the poses yields a colored 3D point
cloud, shown live in a browser viewer (viser, port 8080). The official stack targets
CUDA 12.8 + FlashInfer on NVIDIA GPUs; the code contains a CPU fp32 fallback
(`device = cuda if available else cpu`) and an SDPA attention fallback (`--use_sdpa`) that
Windows users already rely on. We build on those two fallbacks.

## 2. Goals

1. **Phase A — Core demo (approved first):** reconstruct a bundled example scene
   (e.g. `example/courthouse`) locally, view it interactively in the browser; then reconstruct
   a user-shot iPhone video the same way. Add a prediction **exporter** (PLY point cloud +
   camera poses) since upstream `demo.py` never persists results.
2. **Phase B — Gaussian splats:** turn exported poses + points into a trained 3D Gaussian
   Splatting scene using OpenSplat (Metal-accelerated on Apple Silicon), with a fast
   "naive point→Gaussian" converter as fallback/preview. View splats in a local browser viewer.
3. **Phase C — MCP server:** a small local MCP server exposing `reconstruct`, `make_splats`,
   `render_view`, `open_viewer`, `list_scenes` so Claude Code can run the pipeline and return
   rendered images into chat. Registered in the project's `.mcp.json`.

## 3. Non-goals

- Real-time (~20 FPS) performance — that requires NVIDIA hardware; minutes-per-scene is fine.
- The CUDA-only offline batch renderer (`demo_render/`, Kaolin, `render_cuda_ext`) — skipped.
- Sky masking via ONNX (`--mask_sky`) in v1 — optional nicety, only if it works out of the box
  with `onnxruntime` CPU provider.
- Sequences beyond ~300 frames locally (RAM ceiling); long-sequence/windowed mode is out of scope.
- Upstreaming the Mac patch (nice-to-have; not part of done).

## 4. Environment facts (verified 2026-07-07)

- Machine: Apple M1 Pro, 16 GB RAM, 80 GB free disk, macOS 27.0. Homebrew present.
  No conda/uv, system Python 3.9.6 only, no ffmpeg.
- Model: single checkpoint `robbyant/lingbot-map`, 4.63 GB, Apache-2.0, ungated on Hugging Face.
- Repo facts: Python 3.10 expected; `pip install -e .`; demo entry `demo.py`; viewer = viser;
  example scenes bundled in `example/` (courthouse, university, loop, oxford); extra sequences
  in HF dataset `robbyant/lingbot-map-demo`. `demo.py` saves nothing to disk.
- Device logic in `demo.py` (exact): CUDA→bf16/fp16, else CPU→fp32; aggregator cast to dtype,
  heads stay fp32. `--use_sdpa` avoids FlashInfer. `--compile` is CUDA-graph based (must stay off).

## 5. Architecture & layout

```
~/lidar/                        ← git repo (this design doc lives here)
├── docs/superpowers/specs/     ← design + plan docs
├── lingbot-map/                ← upstream clone (own git; patched on branch `mac-support`)
│   └── .venv/                  ← uv-managed Python 3.10 env (torch 2.8.0 arm64 + MPS)
├── demo-kit/                   ← ALL code we write
│   ├── run_demo.sh             ← one-command launcher (env vars, flags, device choice)
│   ├── export_predictions.py   ← pred_dict → scene dir (points.ply, transforms.json, COLMAP txt)
│   ├── points_to_splats.py     ← naive point→Gaussian converter (3DGS-format PLY)
│   ├── splat_viewer/           ← static HTML viewer (Three.js GaussianSplats3D, vendored)
│   ├── mcp_server.py           ← Phase C FastMCP server
│   └── README-mac.md           ← user-facing cheat sheet
├── scenes/                     ← outputs, one dir per scene (gitignored)
│   └── <name>/{points.ply, transforms.json, colmap/, splat.ply, renders/*.png}
└── OpenSplat/                  ← Phase B clone + Metal build (gitignored)
```

`.gitignore`: `lingbot-map/`, `OpenSplat/`, `scenes/`, `.venv/`, checkpoints.

### Phase A components

1. **Environment setup** — `brew install uv ffmpeg`; `uv python install 3.10`; venv inside
   `lingbot-map/`; `torch==2.8.0` + `torchvision==0.23.0` (standard arm64 wheels ship MPS);
   `pip install -e .` with CUDA-only extras (FlashInfer) excluded. `numpy<2` respected.
2. **Mac compatibility patch** (branch `mac-support`, minimal diff to `demo.py` + wherever
   device strings are hardcoded):
   - Device: `cuda → mps → cpu` selection; `--device {auto,cpu,mps}` override flag.
   - Dtype: fp32 on CPU **and** MPS initially (correctness first); optional fp16-on-MPS
     experiment only after CPU/MPS parity is confirmed.
   - Force SDPA path on non-CUDA (behave as if `--use_sdpa` on).
   - Guard `--compile` and any `.cuda()` / CUDA-graph calls behind `device.type == "cuda"`.
   - Launcher sets `PYTORCH_ENABLE_MPS_FALLBACK=1` (per-op CPU fallback for unsupported ops).
3. **Exporter** (`export_predictions.py`) — consumes the same `predictions` dict the viewer
   gets; writes: confidence-filtered colored `points.ply`; camera poses + intrinsics as
   nerfstudio `transforms.json` (primary, simple) and COLMAP text model (secondary, for
   tool compatibility). Intrinsics source verified at implementation time (model predicts them
   VGGT-style, else derive from image size + FOV assumption — flagged as verification step V1).
4. **Demo flow** — smoke test: first ~20 frames of courthouse on CPU → viewer sanity.
   Then same frames on MPS → parity check (camera trajectory shape + depth stats within
   tolerance vs CPU) + timing comparison. Then full scene (~60–100 frames, stride-sampled) on
   the faster correct backend. Then user video: `--video_path` (ffmpeg-backed), shooting tips
   in README-mac.md.

### Phase B components

1. **OpenSplat build** — `brew install cmake opencv`; clone pierotofy/OpenSplat; CMake build
   with Metal (MPS) support per its macOS instructions; input = Phase A's exported
   nerfstudio/COLMAP scene; output = 3DGS `splat.ply`. Budget: tens of minutes training for a
   small scene; iteration count tuned down for demo speed.
2. **Naive converter** (`points_to_splats.py`) — instant fallback: each point → isotropic
   Gaussian (scale from k-NN spacing, opacity fixed, color → SH DC term), written as
   3DGS-format PLY. Runs in seconds; looks fuzzy but always works.
3. **Splat viewer** — vendored static page using Three.js `GaussianSplats3D`, served by
   `python -m http.server` (or the MCP server in Phase C); loads any `scenes/<name>/splat.ply`.

### Phase C components

1. **MCP server** (`mcp_server.py`, Python `mcp`/FastMCP, stdio transport) — tools:
   - `list_scenes()` → names + which artifacts exist
   - `reconstruct(input_path, name, max_frames=100)` → runs patched demo headless + exporter;
     returns stats (frames, points, runtime)
   - `make_splats(name, mode="opensplat"|"naive")` → produces `splat.ply`
   - `render_view(name, azimuth, elevation, distance)` → offscreen render of `points.ply`
     via Open3D → PNG path + MCP image content (splat rendering stays interactive-only in v1)
   - `open_viewer(name, kind="points"|"splats")` → launches viser or splat page, returns URL
   - Long jobs write logs to `scenes/<name>/log.txt`; tools return promptly with progress hints
     (reconstruction of ≤100 frames fits within generous tool timeouts; documented).
2. **Registration** — project-scoped `.mcp.json` in `~/lidar` pointing at the venv's Python;
   verified end-to-end from a Claude Code session (reconstruct → render_view returns an image
   in chat).

## 6. Data flow

video/images → (patched) LingBot-Map streaming inference → predictions{poses, depth, conf, RGB}
→ viser interactive viewer (Phase A view)
→ exporter → `scenes/<name>/{points.ply, transforms.json, colmap/}`
→ OpenSplat (or naive converter) → `splat.ply` → browser splat viewer (Phase B view)
→ MCP tools orchestrate all of the above + Open3D offscreen renders (Phase C)

## 7. Error handling & fallbacks

- **RAM pressure / OOM** (16 GB): default `--first_k`/stride caps (~100 frames @ 518×378),
  `--num_scale_frames 2`, `--keyframe_interval` for longer clips; kill-switch documented.
- **MPS op unsupported / wrong results**: `PYTORCH_ENABLE_MPS_FALLBACK=1` first; if parity
  check fails → ship CPU mode (correct but slow) and record the failing op for follow-up.
- **Checkpoint download failure**: retry via `huggingface_hub` with resume; manual URL in README.
- **OpenSplat build failure**: naive converter keeps Phase B deliverable alive; build issue
  logged as known limitation.
- **Port conflicts**: `--port` flag plumbed through everything.
- **User video quality issues**: README shooting guidance (slow steady motion, good light,
  30–60 s, landscape); `--fps`/`--stride` tuning notes.

## 8. Testing & verification

- **V1 (Phase A gate):** courthouse 20-frame CPU run produces a viewer scene with a smooth
  camera trail and building-shaped point cloud (screenshot saved to `scenes/courthouse/renders/`).
- **V2:** MPS run matches CPU within tolerance (pose trajectory + depth statistics), timed
  speedup recorded in README-mac.md.
- **V3 (Phase A done):** full example scene + one user-provided video reconstruct end-to-end
  via `run_demo.sh`; exporter files load in Open3D without errors.
- **V4 (Phase B done):** `splat.ply` (OpenSplat preferred, naive acceptable) renders in the
  browser splat viewer.
- **V5 (Phase C done):** from Claude Code: `reconstruct` on a small folder → `render_view`
  returns a PNG in chat → `open_viewer` serves the interactive page.

## 9. Risks & open questions (tracked into the plan)

| # | Risk / unknown | Mitigation |
|---|----------------|------------|
| R1 | MPS numerical issues or unsupported ops in the 24-block GCA stack | fp32 + per-op fallback; CPU is the guaranteed baseline |
| R2 | fp32 model (~5–9 GB) + activations near 16 GB RAM | short sequences, `num_scale_frames 2`, downsampled viewer points |
| R3 | Intrinsics availability in `pred_dict` for the exporter | inspect at V1; fallback FOV heuristic |
| R4 | OpenSplat Metal build friction | naive converter fallback keeps B shippable |
| R5 | Upstream repo pins exact CUDA-only deps in `pyproject`/requirements | install with targeted exclusions; documented deviations |
| R6 | viser/tornado etc. version quirks on Python 3.10 mac | pin what upstream pins; smoke test early |

## 9b. Phase D — "World Scanner" dashboard (added 2026-07-09, user-approved)

Single-page local web app at `http://localhost:8100` (FastAPI + uvicorn in the existing venv,
`demo-kit/dashboard/`). Drag-drop video upload with two presets (Drone: fps 6 / Walkthrough:
fps 4; both cap ~100 frames, CPU backend per the V2 decision — MPS OOMs on 16 GB). Jobs run
queued in a worker thread via `run_demo.sh` with live progress parsed from the run log; naive
splats auto-generate after reconstruction. Scene cards (uploads + bundled examples) offer three
views: **Points** (self-contained Three.js binary-PLY viewer + OrbitControls), **Splats**
(existing GaussianSplats3D viewer; "Train HQ" button triggers OpenSplat in background),
**Trajectory** (camera-path ribbon over the cloud + top-down minimap). The MCP server remains
the Claude-facing interface; both surfaces drive the same scripts.

Verification V6: upload-free e2e — dashboard lists courthouse scene, all three views render
(Playwright screenshots); then a real video upload reconstructs end-to-end from the UI.

## 10. Success criteria

Rachel can, on her own Mac, run one command to reconstruct an example scene or her own video
into an interactive 3D point cloud in the browser; produce a Gaussian-splat version viewable in
the browser; and, from Claude Code, ask Claude to reconstruct/render scenes via MCP tools.
