# LingBot-Map World Scanner on this Mac — runbook

Everything below was measured on this machine (MacBook Pro, Apple M1 Pro, 16 GB, macOS 27)
on 2026-07-09. Model: `robbyant/lingbot-map` (`lingbot-map.pt`, 4.63 GB, sha256-verified).

## The easy way — World Scanner dashboard

```bash
demo-kit/run_dashboard.sh          # → http://localhost:8100
```

Drop a video (FPV drone or phone walkthrough), pick **Drone** or **Walkthrough**, watch the
progress bar, then explore the scene three ways: **Points**, **Splats**, **Trajectory**
(flight ribbon + minimap). **Train HQ** starts an OpenSplat training run in the background.

Shooting tips: 30–60 s clips, slow steady motion, good light, avoid spinning in place,
lock exposure if you can. Drone preset samples 6 fps, walkthrough 4 fps, both cap ~100 frames.

## The scriptable way

```bash
# Bundled example scene (interactive viser viewer on :8081):
demo-kit/run_demo.sh --image_folder "$PWD/lingbot-map/example/courthouse" \
  --first_k 80 --num_scale_frames 2 --kv_cache_sliding_window 16 --offload_to_cpu \
  --port 8081 --export_dir "$PWD/scenes/courthouse"

# Your own video, headless export only:
demo-kit/run_demo.sh --video_path ~/Movies/flight.mp4 --fps 6 --first_k 100 \
  --num_scale_frames 2 --kv_cache_sliding_window 16 --offload_to_cpu \
  --no_viewer --export_dir "$PWD/scenes/flight"

# Instant fuzzy splats / HQ trained splats:
lingbot-map/.venv/bin/python demo-kit/points_to_splats.py scenes/flight
OpenSplat/build/opensplat scenes/flight/colmap -n 7000 -o scenes/flight/splat.ply
```

Exports per scene: `points.ply` (colored cloud), `transforms.json` (nerfstudio cameras,
OpenGL c2w), `colmap/` (COLMAP text model + images), `images/` (preprocessed frames),
`splat.ply` (3DGS gaussians).

## Ask Claude instead (MCP)

The `lingbot-map` MCP server is registered in `.mcp.json` (project scope). From Claude Code
in this folder: *"reconstruct ~/Movies/flight.mp4 as 'flight'"*, *"render the courthouse
from above"*, *"open the splat viewer for flight"*. Tools: `reconstruct`, `make_splats`,
`render_view` (returns a PNG into chat), `open_viewer`, `list_scenes`.

## Facts discovered during setup

- torch 2.8.0 (arm64, MPS available) · Python 3.10.20 via uv · numpy 1.26.4
- **Backend decision: CPU.** fp32, ~6.8–11 s/frame (80-frame scene: 545 s inference,
  8.74 M points). Peak RSS 3.9 GB — plenty of headroom.
- **MPS (Apple GPU) is a known limitation**, not a path: after fixing two complex128
  RoPE issues (see `mac-support` branch commits), inference OOMs the 20 GB MPS
  watermark on this 16 GB machine (fp32 attention buffers). Likely viable on 32 GB+
  Macs or with an fp16 aggregator experiment — future work.
- Prediction keys: `world_points`/`world_points_conf` (used for export), `depth`,
  `depth_conf`, `extrinsic` (**c2w** after upstream postprocess — verified empirically
  against `world_points`, see `check_convention.py`), `intrinsic`.
- Viser viewer: launch unsandboxed; port 8080 was flaky on this machine → use `--port 8081`.
- OpenSplat 1.1.5 built **CPU-only** (Metal needs full Xcode, only CommandLineTools
  installed). Measured **~13 s/step** on the courthouse scene → 7000 steps ≈ 25 h, so HQ
  training is impractical until Xcode is installed and OpenSplat is rebuilt with
  `-DGPU_RUNTIME=MPS`. The dashboard's Train HQ button and MCP `make_splats(mode=
  "opensplat")` work (2000 steps, `--cpu`, scene dir as nerfstudio input) but expect
  hours. Naive splats are the practical mode on this machine.
- Splat viewer needs either COOP/COEP headers (dashboard sets them) or
  `sharedMemoryForWorkers:false` (set) — otherwise SharedArrayBuffer errors.
- Memory rules: ≤120 frames per run, keep `--kv_cache_sliding_window 16` and
  `--num_scale_frames 2`. If a run is killed: halve `--first_k` or add `--stride 2`.

## Services

| What | Where | Start |
|---|---|---|
| Dashboard | http://localhost:8100 | `demo-kit/run_dashboard.sh` |
| viser (per-run) | http://localhost:8081 | `run_demo.sh` without `--no_viewer` |
| MCP server | stdio via `.mcp.json` | auto with Claude Code session |
