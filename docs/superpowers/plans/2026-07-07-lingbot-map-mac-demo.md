# LingBot-Map macOS Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run LingBot-Map 3D reconstruction locally on an Apple M1 Pro (16 GB), export point clouds + camera poses, generate Gaussian splats, and expose the pipeline through a local MCP server.

**Architecture:** Clone and minimally patch the upstream CUDA-centric repo (`mac-support` branch: MPS/CPU device selection, SDPA attention, CUDA guards). All new code lives in `demo-kit/`: a prediction exporter (PLY + nerfstudio + COLMAP), a naive point→Gaussian converter, a vendored browser splat viewer, an offscreen renderer, and a FastMCP server that shells out to the pipeline. OpenSplat (Metal build) provides real 3DGS training; the naive converter is the always-works fallback.

**Tech Stack:** Python 3.10 (uv-managed venv), PyTorch 2.8.0 arm64 (MPS), viser (upstream viewer), numpy<2, scipy, Open3D ≥0.19, OpenSplat (C++/libtorch/Metal), Three.js GaussianSplats3D, Python `mcp` SDK (FastMCP).

**Spec:** `docs/superpowers/specs/2026-07-07-lingbot-map-demo-design.md`

---

## Ground rules for the executor

- **Two git repos are in play.** `~/lidar` is ours — commit every task there as instructed. `~/lidar/lingbot-map` is the upstream clone — its Mac patches are committed on a local branch `mac-support` (never pushed).
- **Long-running inference commands** must be launched in the background with logs (`nohup ... > log.txt 2>&1 &`) and polled, because they can exceed foreground timeouts. Exact commands are given per task.
- **Expected timings** are estimates on M1 Pro; if a step takes >3× the estimate, stop and investigate memory pressure first (`ps -o rss= -p <pid>`).
- **RAM budget is the #1 constraint** (16 GB total). Never raise `--kv_cache_sliding_window` above 16 or frame counts above ~120 locally without checking RSS stays under ~12 GB.
- All `python`/`pytest` invocations use the venv binary `~/lidar/lingbot-map/.venv/bin/python` unless stated otherwise. `$ROOT` means `/Users/hempopat/lidar`.

## File map (what we create)

```
~/lidar/
├── .gitignore                          Task 1
├── .mcp.json                           Task 17
├── demo-kit/
│   ├── requirements.txt                Task 3
│   ├── run_demo.sh                     Task 7
│   ├── export_predictions.py           Task 8   (PLY/transforms/COLMAP writers + key normalizer)
│   ├── check_convention.py             Task 9   (empirical c2w-vs-w2c pose convention test)
│   ├── compare_runs.py                 Task 10  (CPU vs MPS parity)
│   ├── points_to_splats.py             Task 12  (naive 3DGS PLY converter)
│   ├── splat_viewer/viewer.html        Task 13  (vendor/ JS is downloaded, gitignored)
│   ├── render_scene.py                 Task 16  (Open3D offscreen render → PNG)
│   ├── mcp_server.py                   Task 17
│   ├── README-mac.md                   Task 11
│   └── tests/
│       ├── test_export.py              Task 8
│       ├── test_splats.py              Task 12
│       └── test_render.py              Task 16
├── lingbot-map/                        Task 3 (clone; patched Tasks 5–6)
├── models/lingbot-map/                 Task 4 (checkpoint, ~4.6 GB)
├── OpenSplat/                          Task 14
└── scenes/<name>/                      outputs: images/, points.ply, transforms.json,
                                        colmap/, splat.ply, renders/, log.txt
```

---

### Task 1: Project scaffolding

**Files:** Create: `.gitignore`

- [ ] **Step 1: Create directories and .gitignore**

```bash
cd /Users/hempopat/lidar
mkdir -p demo-kit/tests demo-kit/splat_viewer scenes models
cat > .gitignore <<'EOF'
lingbot-map/
OpenSplat/
libtorch*/
scenes/
models/
.venv/
__pycache__/
*.pyc
.DS_Store
demo-kit/splat_viewer/vendor/
EOF
```

- [ ] **Step 2: Commit**

```bash
git add .gitignore && git commit -m "chore: scaffold project layout and gitignore"
```

### Task 2: Homebrew toolchain

- [ ] **Step 1: Install tools** (~2–5 min)

```bash
brew install uv ffmpeg cmake git-lfs && git lfs install
```

- [ ] **Step 2: Verify**

```bash
uv --version && ffmpeg -version | head -1 && cmake --version | head -1
```
Expected: three version lines, no errors. (uv ≥0.4, any ffmpeg 6/7, cmake ≥3.24.)

- [ ] **Step 3: Install Python 3.10 via uv**

```bash
uv python install 3.10 && uv python list | grep 3.10
```
Expected: a `cpython-3.10.x` line marked as installed.

### Task 3: Clone upstream, create venv, install dependencies

**Files:** Create: `demo-kit/requirements.txt`

- [ ] **Step 1: Clone**

```bash
cd /Users/hempopat/lidar && git clone https://github.com/Robbyant/lingbot-map.git
ls lingbot-map/example/
```
Expected: directories `courthouse  loop  oxford  university` (any subset ok — note which exist).

- [ ] **Step 2: Check example images are real files, not LFS pointers**

```bash
FIRST=$(find lingbot-map/example -type f | head -1); head -c 60 "$FIRST" | cat -v; echo; du -sh lingbot-map/example
```
If output starts with `version https://git-lfs`, run: `cd lingbot-map && git lfs pull && cd ..`
Expected after: image bytes (e.g. `M-^?M-^X` JPEG magic), example/ tens–hundreds of MB.

- [ ] **Step 3: Create venv + install torch (arm64 wheels include MPS)** (~2 min)

```bash
cd /Users/hempopat/lidar/lingbot-map
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.8.0 torchvision==0.23.0
.venv/bin/python -c "import torch; print(torch.__version__, 'mps:', torch.backends.mps.is_available())"
```
Expected: `2.8.0 mps: True`. If torch 2.8.0 has no macOS arm64 wheel, fall back to the nearest available 2.8.x/2.7.x: `uv pip install --python .venv/bin/python 'torch>=2.7,<2.9' 'torchvision>=0.22,<0.24'` and record the chosen version in README-mac.md later.

- [ ] **Step 4: Install the package**

```bash
uv pip install --python .venv/bin/python -e .
```
If this **fails on a CUDA-only dep** (flashinfer/kaolin mentioned in the error): install without deps, then everything except those:
```bash
uv pip install --python .venv/bin/python -e . --no-deps
grep -v -iE "flashinfer|kaolin|onnxruntime-gpu" requirements.txt > requirements-mac.txt
uv pip install --python .venv/bin/python -r requirements-mac.txt
```
(If there's no `requirements.txt`, read deps from `pyproject.toml` and install them individually, skipping flashinfer/kaolin.)

- [ ] **Step 5: Pin numpy<2 and install demo-kit deps**

```bash
cat > /Users/hempopat/lidar/demo-kit/requirements.txt <<'EOF'
numpy==1.26.4
scipy>=1.10,<1.14
open3d>=0.19
opencv-python>=4.8
mcp[cli]>=1.2
pytest>=8
EOF
uv pip install --python .venv/bin/python -r /Users/hempopat/lidar/demo-kit/requirements.txt
```

- [ ] **Step 6: Verify imports + hide venv from upstream git**

```bash
.venv/bin/python -c "import lingbot_map, viser, numpy; print('lingbot_map OK, numpy', numpy.__version__)"
echo ".venv/" >> .git/info/exclude
```
Expected: `lingbot_map OK, numpy 1.26.4`. If `viser` is missing: `uv pip install --python .venv/bin/python viser`.

- [ ] **Step 7: Commit (ours)**

```bash
cd /Users/hempopat/lidar && git add demo-kit/requirements.txt && git commit -m "chore: pin mac python deps for demo-kit"
```

### Task 4: Download the model checkpoint (~4.6 GB)

- [ ] **Step 1: Download via huggingface CLI** (background; minutes, connection-dependent)

```bash
cd /Users/hempopat/lidar
V=lingbot-map/.venv/bin
("$V/hf" download robbyant/lingbot-map --local-dir models/lingbot-map \
  || "$V/huggingface-cli" download robbyant/lingbot-map --local-dir models/lingbot-map) \
  > models/download.log 2>&1 &
echo "started: $!"
```

- [ ] **Step 2: Poll until done, then identify the checkpoint file**

```bash
tail -2 /Users/hempopat/lidar/models/download.log
ls -lh /Users/hempopat/lidar/models/lingbot-map/
```
Expected: one or more `*.pt` (or `*.safetensors`) files, largest ~4.6 GB. Record the exact filename — `run_demo.sh` (Task 7) auto-picks `*.pt`; if it's `.safetensors` or nested, adjust the `MODEL=` line there accordingly.

### Task 5: Upstream Mac branch — CUDA audit and guards

**Files:** Modify: files inside `lingbot-map/` flagged by grep (package code, not demo.py yet)

- [ ] **Step 1: Create branch**

```bash
cd /Users/hempopat/lidar/lingbot-map && git checkout -b mac-support
```

- [ ] **Step 2: Audit CUDA-only call sites**

```bash
grep -rnE "\.cuda\(|torch\.cuda\.|autocast|flashinfer|torch\.load" --include="*.py" lingbot_map/ demo.py | grep -v test
```

- [ ] **Step 3: Apply these transformation rules to every hit** (leave `torch.cuda.is_available()` conditionals that already guard correctly):

| Pattern found | Replace with |
|---|---|
| `x.cuda()` | `x.to(device)` (use the device variable in scope; if none, thread it in from the caller) |
| `torch.cuda.synchronize()` | `if torch.cuda.is_available(): torch.cuda.synchronize()`<br>`elif torch.backends.mps.is_available(): torch.mps.synchronize()` |
| `torch.cuda.empty_cache()` | wrap in `if torch.cuda.is_available():` |
| `torch.autocast("cuda", ...)` or `autocast(device_type="cuda", ...)` | `torch.autocast(device_type=device.type, ...)` — but if the block is `enabled=False` (the fp32 head trick), it is device-agnostic: change device_type the same way, behavior is unchanged |
| module-level `import flashinfer` | wrap: `try: import flashinfer`<br>`except ImportError: flashinfer = None` (SDPA path must not touch it; verify the `use_sdpa` branch never references it) |
| `torch.load(path)` without `map_location` | `torch.load(path, map_location="cpu")` (model is `.to(device)`-ed afterwards) |

- [ ] **Step 4: Verify package still imports and SDPA attention path exists**

```bash
.venv/bin/python -c "import lingbot_map; print('import OK')"
grep -rn "use_sdpa\|scaled_dot_product_attention" --include="*.py" lingbot_map/ | head -5
```
Expected: `import OK`, and at least one `scaled_dot_product_attention` hit (that's the non-flashinfer path).

- [ ] **Step 5: Commit (upstream repo, local branch)**

```bash
git add -A && git commit -m "mac: guard CUDA-only calls for MPS/CPU execution"
```

### Task 6: Patch demo.py — device selection, --no_viewer, --export_dir

**Files:** Modify: `lingbot-map/demo.py`

- [ ] **Step 1: Replace device/dtype selection.** Find (verified present at research time):

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```
Replace with:
```python
def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

device = pick_device(args.device)
```
The dtype block below it (`bf16/fp16 if cuda else fp32`) already yields fp32 for MPS/CPU because it checks `torch.cuda.is_available()` — leave its logic, but confirm it doesn't crash when device is mps (it must not call `torch.cuda.get_device_capability()` unless cuda is available).

- [ ] **Step 2: Add CLI args** next to the existing argparse definitions:

```python
parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="Compute device (auto = cuda > mps > cpu)")
parser.add_argument("--no_viewer", action="store_true", help="Exit after inference/export without launching viser")
parser.add_argument("--export_dir", type=str, default=None, help="Export PLY/poses/COLMAP scene to this directory")
```

- [ ] **Step 3: Force SDPA and disable compile off-CUDA.** Immediately after `device = pick_device(args.device)`:

```python
if device.type != "cuda":
    if not args.use_sdpa:
        print("Non-CUDA device: forcing --use_sdpa (FlashInfer unavailable).")
        args.use_sdpa = True
    if args.compile:
        print("Non-CUDA device: disabling --compile (CUDA-graph warmup only).")
        args.compile = False
```

- [ ] **Step 4: Wire export + viewer skip.** Find the viewer construction (`viewer = PointCloudViewer(` — it receives `prepare_for_visualization(predictions, images_cpu)`; the two local variable names were verified at research time, adjust if renamed). Insert **before** it:

```python
if args.export_dir:
    from export_predictions import export_scene
    export_scene(predictions, images_cpu, args.export_dir, conf_threshold=args.conf_threshold)
if args.no_viewer:
    print("Done (--no_viewer set; skipping viser).")
    return
```
(If the enclosing scope is module-level rather than a function, use `sys.exit(0)` instead of `return` and `import sys` at top.)

- [ ] **Step 5: Syntax check + commit**

```bash
.venv/bin/python -m py_compile demo.py && echo SYNTAX-OK
git add demo.py && git commit -m "mac: device selection, --no_viewer, --export_dir hooks"
```

### Task 7: run_demo.sh + CPU smoke test (V1)

**Files:** Create: `demo-kit/run_demo.sh`

- [ ] **Step 1: Write the launcher**

```bash
cat > /Users/hempopat/lidar/demo-kit/run_demo.sh <<'EOF'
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
EOF
chmod +x /Users/hempopat/lidar/demo-kit/run_demo.sh
```

- [ ] **Step 2: CPU smoke run — 12 frames, memory-lean flags** (est. 5–15 min; background):

```bash
cd /Users/hempopat/lidar && mkdir -p scenes/smoke
nohup demo-kit/run_demo.sh --device cpu \
  --image_folder "$PWD/lingbot-map/example/courthouse" \
  --first_k 12 --num_scale_frames 2 --kv_cache_sliding_window 16 \
  --offload_to_cpu > scenes/smoke/log.txt 2>&1 &
echo $! > scenes/smoke/pid
```

- [ ] **Step 3: Poll progress and RAM**

```bash
tail -5 /Users/hempopat/lidar/scenes/smoke/log.txt; ps -o rss= -p "$(cat /Users/hempopat/lidar/scenes/smoke/pid)" | awk '{printf "RSS %.1f GB\n", $1/1048576}'
```
Expected: frame-progress lines; RSS < 12 GB. **Failure modes:** `zsh: killed` / RSS climbing past 13 GB → OOM: retry with `--first_k 8 --kv_cache_sliding_window 8`. Import error → recheck Task 3/5.

- [ ] **Step 4: Verify the viewer is live (V1 gate)**

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8080
```
Expected: `200`, and log contains `3D viewer at http://localhost:8080`. Open http://localhost:8080 in a browser (or screenshot via Playwright MCP if available) — expect a building-shaped point cloud with a short camera trail. Save evidence: screenshot to `scenes/smoke/renders/viewer-cpu.png` (create dir). Record per-frame seconds from the log into a scratch note for Task 10's table.

- [ ] **Step 5: Stop the viewer, commit**

```bash
kill "$(cat /Users/hempopat/lidar/scenes/smoke/pid)" 2>/dev/null || true
cd /Users/hempopat/lidar && git add demo-kit/run_demo.sh && git commit -m "feat: mac launcher script; CPU smoke test passes (V1)"
```

### Task 8: Exporter — TDD against synthetic predictions

**Files:** Create: `demo-kit/export_predictions.py`, `demo-kit/tests/test_export.py`

- [ ] **Step 1: Write the failing tests**

```python
# demo-kit/tests/test_export.py
import json, struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_predictions import normalize_predictions, export_scene, read_ply, rotmat2qvec

def synthetic_pred():
    N, H, W = 2, 3, 4
    K = np.array([[2.0, 0, 1.5], [0, 2.0, 1.0], [0, 0, 1]], dtype=np.float32)
    depth = np.full((N, H, W), 2.0, dtype=np.float32)
    conf = np.stack([np.full((H, W), 2.0), np.full((H, W), 0.5)]).astype(np.float32)
    poses = np.stack([np.eye(4), np.eye(4)]).astype(np.float32)
    poses[1, 0, 3] = 1.0  # frame 1: camera moved +1 in x (c2w)
    images = np.random.default_rng(0).random((N, 3, H, W)).astype(np.float32)
    return {"extrinsics": poses, "depths": depth, "depth_conf": conf,
            "intrinsics": np.stack([K, K])}, images

def test_normalize_maps_candidate_keys():
    pred, _ = synthetic_pred()
    out = normalize_predictions(pred)
    assert set(out) >= {"poses_c2w", "depth", "conf", "intrinsics"}
    assert out["depth"].shape == (2, 3, 4)

def test_normalize_raises_listing_keys():
    try:
        normalize_predictions({"bogus": np.zeros(3)})
        assert False, "should raise"
    except KeyError as e:
        assert "bogus" in str(e)

def test_export_scene_end_to_end(tmp_path):
    pred, images = synthetic_pred()
    export_scene(pred, images, tmp_path, conf_threshold=1.0, poses_are_w2c=False)
    xyz, rgb = read_ply(tmp_path / "points.ply")
    assert xyz.shape == (12, 3)          # only frame 0 passes conf filter (3*4 px)
    # pixel (u=0,v=0): x=(0-1.5)/2*2=-1.5, y=(0-1.0)/2*2=-1.0, z=2
    assert np.allclose(xyz[0], [-1.5, -1.0, 2.0], atol=1e-5)
    t = json.loads((tmp_path / "transforms.json").read_text())
    assert t["fl_x"] == 2.0 and len(t["frames"]) == 2
    m1 = np.array(t["frames"][1]["transform_matrix"])
    assert np.isclose(m1[0, 3], 1.0)     # translation survives OpenGL flip
    imtxt = (tmp_path / "colmap/sparse/0/images.txt").read_text()
    assert "frame_00001.png" in imtxt and imtxt.count("\n") >= 4
    assert (tmp_path / "images/frame_00000.png").exists()

def test_rotmat2qvec_identity():
    assert np.allclose(rotmat2qvec(np.eye(3)), [1, 0, 0, 0])
```

- [ ] **Step 2: Run tests — expect failure**

```bash
cd /Users/hempopat/lidar && lingbot-map/.venv/bin/python -m pytest demo-kit/tests/test_export.py -q
```
Expected: `ImportError`/`ModuleNotFoundError` (export_predictions doesn't exist).

- [ ] **Step 3: Implement the exporter**

```python
# demo-kit/export_predictions.py
"""Export LingBot-Map predictions: points.ply, transforms.json (nerfstudio, OpenGL c2w),
COLMAP text model (OpenCV w2c), and the preprocessed frames as PNGs."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import cv2

CANDIDATE_KEYS = {
    "poses_c2w": ("extrinsic", "extrinsics", "camera_poses", "poses", "c2w", "cam_to_world"),
    "depth": ("depth", "depths", "depth_map", "depth_maps"),
    "conf": ("depth_conf", "conf", "confidence", "depth_confidence"),
    "intrinsics": ("intrinsic", "intrinsics", "K", "Ks"),
    "points": ("world_points", "points", "pts3d", "point_map", "world_points_from_depth"),
}

def _np(v):
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

def normalize_predictions(pred: dict) -> dict:
    out = {}
    for canon, names in CANDIDATE_KEYS.items():
        for n in names:
            if n in pred and pred[n] is not None:
                out[canon] = _np(pred[n]).squeeze()
                break
    have_geom = all(k in out for k in ("depth", "poses_c2w", "intrinsics"))
    if "points" not in out and not have_geom:
        raise KeyError(f"export needs 'points' or depth+poses+intrinsics; "
                       f"matched {sorted(out)} from available {sorted(pred.keys())}")
    return out

def _as_4x4(poses):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.shape[-2:] == (3, 4):
        pad = np.zeros(poses.shape[:-2] + (1, 4)); pad[..., 0, 3] = 1.0
        poses = np.concatenate([poses, pad], axis=-2)
    return poses

def _images_hwc_uint8(images):
    im = _np(images)
    if im.ndim == 4 and im.shape[1] == 3:      # (N,3,H,W)
        im = im.transpose(0, 2, 3, 1)
    if im.dtype != np.uint8:
        im = (np.clip(im, 0, 1) * 255).astype(np.uint8)
    return im

def unproject(depth, K, c2w):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    cam = np.stack([x, y, depth, np.ones_like(depth)], -1).reshape(-1, 4)
    return (cam @ c2w.T)[:, :3]

def write_ply(path, xyz, rgb):
    n = len(xyz)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    dt = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)])
    arr = np.empty(n, dtype=dt)
    arr["xyz"], arr["rgb"] = xyz.astype(np.float32), rgb.astype(np.uint8)
    with open(path, "wb") as f:
        f.write(header.encode("ascii")); arr.tofile(f)

def read_ply(path):
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    n = int([l for l in data[:end].decode().splitlines() if l.startswith("element vertex")][0].split()[-1])
    arr = np.frombuffer(data[end:], dtype=np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)]), count=n)
    return arr["xyz"].copy(), arr["rgb"].copy()

def rotmat2qvec(R):
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([[Rxx - Ryy - Rzz, 0, 0, 0],
                  [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                  [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                  [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    vals, vecs = np.linalg.eigh(K)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return q * (1 if q[0] >= 0 else -1)

def export_scene(pred, images, out_dir, conf_threshold=1.0, poses_are_w2c=False,
                 max_colmap_points=200_000):
    out = Path(out_dir); (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "colmap/sparse/0").mkdir(parents=True, exist_ok=True)
    p = normalize_predictions(pred)
    im = _images_hwc_uint8(images)
    N, H, W = im.shape[:3]
    poses = _as_4x4(p["poses_c2w"])
    if poses_are_w2c:
        poses = np.linalg.inv(poses)                      # now c2w
    Ks = np.asarray(p["intrinsics"], dtype=np.float64) if "intrinsics" in p else \
        np.tile(np.array([[0.7 * W, 0, W / 2], [0, 0.7 * W, H / 2], [0, 0, 1]]), (N, 1, 1))
    if Ks.ndim == 2:
        Ks = np.tile(Ks, (N, 1, 1))
    conf = p.get("conf", np.full((N, H, W), np.inf))
    depth = p.get("depth")
    all_xyz, all_rgb = [], []
    for i in range(N):
        cv2.imwrite(str(out / "images" / f"frame_{i:05d}.png"), im[i][:, :, ::-1])
        if "points" in p:
            pts = p["points"][i].reshape(-1, 3)
        else:
            pts = unproject(depth[i].astype(np.float64), Ks[i], poses[i])
        keep = (conf[i].reshape(-1) >= conf_threshold)
        if depth is not None:
            keep &= depth[i].reshape(-1) > 0
        all_xyz.append(pts[keep]); all_rgb.append(im[i].reshape(-1, 3)[keep])
    xyz, rgb = np.concatenate(all_xyz), np.concatenate(all_rgb)
    write_ply(out / "points.ply", xyz, rgb)
    K0 = Ks[0]
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    frames = [{"file_path": f"images/frame_{i:05d}.png",
               "transform_matrix": (poses[i] @ flip).tolist()} for i in range(N)]
    (out / "transforms.json").write_text(json.dumps({
        "camera_model": "PINHOLE", "fl_x": float(K0[0, 0]), "fl_y": float(K0[1, 1]),
        "cx": float(K0[0, 2]), "cy": float(K0[1, 2]), "w": W, "h": H,
        "ply_file_path": "points.ply", "frames": frames}, indent=2))
    with open(out / "colmap/sparse/0/cameras.txt", "w") as f:
        f.write("# Camera list: CAMERA_ID MODEL W H fx fy cx cy\n")
        f.write(f"1 PINHOLE {W} {H} {K0[0,0]} {K0[1,1]} {K0[0,2]} {K0[1,2]}\n")
    with open(out / "colmap/sparse/0/images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
        for i in range(N):
            w2c = np.linalg.inv(poses[i]); q = rotmat2qvec(w2c[:3, :3]); t = w2c[:3, 3]
            f.write(f"{i+1} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} 1 frame_{i:05d}.png\n\n")
    idx = np.random.default_rng(0).choice(len(xyz), min(max_colmap_points, len(xyz)), replace=False)
    with open(out / "colmap/sparse/0/points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for j, k in enumerate(idx):
            f.write(f"{j+1} {xyz[k,0]} {xyz[k,1]} {xyz[k,2]} {rgb[k,0]} {rgb[k,1]} {rgb[k,2]} 0.0\n")
    images_link = out / "colmap/images"
    if not images_link.exists():
        images_link.symlink_to(Path("..") / "images")
    print(f"Exported {len(xyz):,} points, {N} cameras -> {out}")
```

- [ ] **Step 4: Run tests — expect pass**

```bash
cd /Users/hempopat/lidar && lingbot-map/.venv/bin/python -m pytest demo-kit/tests/test_export.py -q
```
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add demo-kit/export_predictions.py demo-kit/tests/test_export.py
git commit -m "feat: prediction exporter (PLY, nerfstudio transforms, COLMAP text) with tests"
```

### Task 9: Wire exporter to a real run; resolve key names and pose convention

**Files:** Create: `demo-kit/check_convention.py`. Possibly modify: `CANDIDATE_KEYS` in `demo-kit/export_predictions.py`.

- [ ] **Step 1: Dump real prediction keys.** Run a 6-frame CPU reconstruction with export (est. 3–8 min):

```bash
cd /Users/hempopat/lidar
nohup demo-kit/run_demo.sh --device cpu \
  --image_folder "$PWD/lingbot-map/example/courthouse" \
  --first_k 6 --num_scale_frames 2 --kv_cache_sliding_window 16 \
  --export_dir "$PWD/scenes/keycheck" --no_viewer > scenes/keycheck.log 2>&1 &
```
Poll `tail scenes/keycheck.log`. **If it fails with our exporter's `KeyError`**, the error message lists the real key names — add them to the front of the matching `CANDIDATE_KEYS` tuple, rerun, and update the Task 8 tests only if a canonical assumption (shapes/semantics) was wrong. **If it fails inside demo.py** (variable names differ), fix the Task 6 Step 4 insertion to match actual local names.

- [ ] **Step 2: Verify export artifacts**

```bash
ls -lh scenes/keycheck/{points.ply,transforms.json} scenes/keycheck/colmap/sparse/0/
lingbot-map/.venv/bin/python - <<'EOF'
import open3d as o3d
p = o3d.io.read_point_cloud("scenes/keycheck/points.ply")
print("open3d loaded:", len(p.points), "points")
EOF
```
Expected: files exist; open3d loads >10,000 points without error.

- [ ] **Step 3: Write the pose-convention checker**

```python
# demo-kit/check_convention.py
"""Decide whether exported poses were c2w or w2c: unproject two overlapping frames'
depths under each interpretation; the correct one aligns the two clouds in world space."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from export_predictions import read_ply, unproject

def score(scene_dir, invert):
    t = json.loads((Path(scene_dir) / "transforms.json").read_text())
    # reuse the raw per-frame arrays saved by the debug npz (written in step 4 below)
    d = np.load(Path(scene_dir) / "debug_frames.npz")
    K = np.array([[t["fl_x"], 0, t["cx"]], [0, t["fl_y"], t["cy"]], [0, 0, 1]])
    clouds = []
    for i in (0, len(d["depth"]) - 1):
        pose = d["poses"][i]
        pose = np.linalg.inv(pose) if invert else pose
        pts = unproject(d["depth"][i].astype(np.float64), K, pose)
        sel = np.random.default_rng(0).choice(len(pts), min(2000, len(pts)), replace=False)
        clouds.append(pts[sel])
    dist, _ = cKDTree(clouds[0]).query(clouds[1], k=1)
    return float(np.median(dist))

if __name__ == "__main__":
    scene = sys.argv[1]
    as_c2w, as_w2c = score(scene, False), score(scene, True)
    verdict = "c2w (poses_are_w2c=False)" if as_c2w <= as_w2c else "w2c (poses_are_w2c=True)"
    print(f"median NN dist  c2w={as_c2w:.4f}  w2c={as_w2c:.4f}  ->  poses are {verdict}")
```

- [ ] **Step 4: Save debug arrays + run the checker.** Add temporarily at the end of `export_scene` (before the final `print`): `np.savez(out / "debug_frames.npz", poses=poses, depth=depth if depth is not None else np.zeros(1))`. Rerun Step 1's command (fast, cached model), then:

```bash
cd /Users/hempopat/lidar/demo-kit && ../lingbot-map/.venv/bin/python check_convention.py ../scenes/keycheck
```
Expected: one interpretation's median distance clearly smaller (≥2× gap). **If `w2c` wins:** in demo.py's Task 6 insertion, change to `export_scene(..., poses_are_w2c=True)` and note it in README-mac.md. Then remove the temporary `np.savez` line? **No — keep it**: it costs little and Task 10's parity check reads the same file. Make it permanent.

- [ ] **Step 5: Commit (both repos if demo.py changed)**

```bash
cd /Users/hempopat/lidar/lingbot-map && git diff --quiet demo.py || git commit -am "mac: set pose convention for exporter"
cd /Users/hempopat/lidar && git add demo-kit/ && git commit -m "feat: pose-convention checker; exporter verified against real run"
```

### Task 10: MPS run, parity check, backend decision (V2)

**Files:** Create: `demo-kit/compare_runs.py`

- [ ] **Step 1: Rerun the same 6 frames on MPS** (est. 1–4 min):

```bash
cd /Users/hempopat/lidar
nohup demo-kit/run_demo.sh --device mps \
  --image_folder "$PWD/lingbot-map/example/courthouse" \
  --first_k 6 --num_scale_frames 2 --kv_cache_sliding_window 16 \
  --export_dir "$PWD/scenes/keycheck-mps" --no_viewer > scenes/keycheck-mps.log 2>&1 &
```
Watch the log for `NotImplementedError` on MPS ops — `PYTORCH_ENABLE_MPS_FALLBACK=1` should absorb them (printed as warnings). Hard crash ⇒ record the op, declare MPS unusable, and continue with CPU (skip Step 3's decision — CPU wins by default).

- [ ] **Step 2: Write the parity comparator**

```python
# demo-kit/compare_runs.py
"""Compare two exported runs (CPU vs MPS): pose trajectory RMSE + cloud bbox ratio."""
import json, sys
from pathlib import Path
import numpy as np
from export_predictions import read_ply

def load(scene):
    t = json.loads((Path(scene) / "transforms.json").read_text())
    M = np.array([f["transform_matrix"] for f in t["frames"]])
    xyz, _ = read_ply(Path(scene) / "points.ply")
    return M[:, :3, 3], xyz

a, b = sys.argv[1], sys.argv[2]
ta, xa = load(a); tb, xb = load(b)
extent = np.linalg.norm(ta.max(0) - ta.min(0)) + 1e-9
rmse = float(np.sqrt(((ta - tb) ** 2).sum(1).mean()))
ratio = np.linalg.norm(xa.max(0) - xa.min(0)) / (np.linalg.norm(xb.max(0) - xb.min(0)) + 1e-9)
ok = rmse < 0.05 * extent and 0.9 < ratio < 1.1
print(f"traj RMSE {rmse:.5f} ({100*rmse/extent:.1f}% of extent), bbox ratio {ratio:.3f} -> "
      f"{'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
```

- [ ] **Step 3: Run parity + decide backend**

```bash
cd /Users/hempopat/lidar/demo-kit
../lingbot-map/.venv/bin/python compare_runs.py ../scenes/keycheck ../scenes/keycheck-mps
```
Expected: `PASS`. Compare wall-clock from the two logs (`grep -i "fps\|time\|s/frame"` or timestamps). **Decision rule:** MPS parity PASS → default device stays `auto` (MPS). Parity FAIL or crash → pin `--device cpu` in README examples and record the failure verbatim in README-mac.md.

- [ ] **Step 4: Commit**

```bash
cd /Users/hempopat/lidar && git add demo-kit/compare_runs.py && git commit -m "feat: CPU/MPS parity comparator; record backend decision (V2)"
```

### Task 11: Full example scene + own-video guide + README (V3)

**Files:** Create: `demo-kit/README-mac.md`

- [ ] **Step 1: Full courthouse run with export** (~80 frames; est. 5–20 min on MPS, up to ~45 min CPU; background + poll):

```bash
cd /Users/hempopat/lidar
nohup demo-kit/run_demo.sh \
  --image_folder "$PWD/lingbot-map/example/courthouse" \
  --first_k 80 --num_scale_frames 2 --kv_cache_sliding_window 16 --offload_to_cpu \
  --export_dir "$PWD/scenes/courthouse" > scenes/courthouse-run.log 2>&1 &
```
(Uses the Task 10 backend decision; add `--device cpu` if that was the verdict.) Poll RSS as in Task 7. When the log prints the viewer URL, open/screenshot http://localhost:8080 → save to `scenes/courthouse/renders/viewer.png`. This is the flagship demo moment — leave the viewer running for the user and tell them the URL when reporting.

- [ ] **Step 2: Write README-mac.md**

```markdown
# LingBot-Map on this Mac — cheat sheet

Everything runs through `demo-kit/run_demo.sh` (wraps upstream demo.py with the
Mac patch: auto device cuda>mps>cpu, SDPA attention, fp32).

## Reconstruct a bundled example
    demo-kit/run_demo.sh --image_folder "$PWD/lingbot-map/example/courthouse" \
      --first_k 80 --num_scale_frames 2 --kv_cache_sliding_window 16 \
      --export_dir "$PWD/scenes/courthouse"
Viewer: http://localhost:8080 (Ctrl-C to stop). Exports land in scenes/<name>/.

## Reconstruct your own video
1. Shoot 30–60 s: move SLOWLY and steadily (walking pace), keep the scene lit,
   avoid pure rotation in place, lock exposure if possible, landscape orientation.
2. Run:
    demo-kit/run_demo.sh --video_path ~/Movies/myroom.mp4 --fps 4 \
      --first_k 100 --num_scale_frames 2 --kv_cache_sliding_window 16 \
      --export_dir "$PWD/scenes/myroom"
   (`--fps 4` samples 4 frames/sec; raise for slow footage, lower for long clips.)

## Memory rules of thumb (16 GB machine)
- ≤120 frames per run; keep `--kv_cache_sliding_window 16` and `--num_scale_frames 2`.
- If the process is killed: halve `--first_k`, or add `--stride 2`.

## Gaussian splats (Phase B)
    lingbot-map/.venv/bin/python demo-kit/points_to_splats.py scenes/myroom      # instant, fuzzy
    OpenSplat/build/opensplat scenes/myroom/colmap -n 7000 -o scenes/myroom/splat.ply  # trained
View: python3 -m http.server 8090 -d "$PWD" then
http://localhost:8090/demo-kit/splat_viewer/viewer.html?file=/scenes/myroom/splat.ply

## Facts discovered during setup (fill during execution)
- torch version: __ ; backend decision: __ (parity: __) ; s/frame CPU __ / MPS __
- prediction keys used: __ ; pose convention: __ (c2w|w2c)
```
Fill every `__` with the values recorded in Tasks 3/9/10 before committing.

- [ ] **Step 3: Commit (V3 gate)**

```bash
cd /Users/hempopat/lidar && git add demo-kit/README-mac.md && git commit -m "docs: mac runbook; full example scene reconstructed (V3)"
```
The **user's own video** half of V3 happens when the user supplies footage — the README command is the deliverable; validate it with the user's file when provided.

### Task 12: Naive point→Gaussian converter (TDD)

**Files:** Create: `demo-kit/points_to_splats.py`, `demo-kit/tests/test_splats.py`

- [ ] **Step 1: Write the failing tests**

```python
# demo-kit/tests/test_splats.py
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_predictions import write_ply
from points_to_splats import convert, read_3dgs_header

def test_convert_produces_valid_3dgs_ply(tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.random((500, 3)).astype(np.float32)
    rgb = (rng.random((500, 3)) * 255).astype(np.uint8)
    (tmp_path / "s").mkdir()
    write_ply(tmp_path / "s/points.ply", xyz, rgb)
    out = convert(tmp_path / "s")
    names, count = read_3dgs_header(out)
    assert count == 500
    for field in ("x", "f_dc_0", "opacity", "scale_0", "rot_0", "rot_3"):
        assert field in names
    body = np.fromfile(out, dtype=np.float32, offset=out.stat().st_size - count * len(names) * 4)
    body = body.reshape(count, len(names))
    scales = body[:, names.index("scale_0")]
    assert np.isfinite(scales).all() and scales.max() < 0  # log-scale of radii < 1
```

- [ ] **Step 2: Run tests — expect ImportError**

```bash
cd /Users/hempopat/lidar && lingbot-map/.venv/bin/python -m pytest demo-kit/tests/test_splats.py -q
```

- [ ] **Step 3: Implement**

```python
# demo-kit/points_to_splats.py
"""Instant point-cloud -> 3D Gaussian Splatting PLY (no training). Fuzzy but always works.
Usage: python points_to_splats.py <scene_dir with points.ply> [out.ply]"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from export_predictions import read_ply

SH_C0 = 0.28209479177387814
FIELDS = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
          + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])

def read_3dgs_header(path):
    head = Path(path).read_bytes()[:4096].split(b"end_header\n")[0].decode()
    names = [l.split()[-1] for l in head.splitlines() if l.startswith("property")]
    count = int([l for l in head.splitlines() if l.startswith("element vertex")][0].split()[-1])
    return names, count

def convert(scene_dir, out_path=None, max_points=1_500_000):
    scene = Path(scene_dir)
    xyz, rgb = read_ply(scene / "points.ply")
    if len(xyz) > max_points:
        sel = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    d, _ = cKDTree(xyz).query(xyz, k=4)
    radii = np.clip(d[:, 1:].mean(1) * 0.7, 1e-4, 0.5)
    n = len(xyz)
    cols = {f: np.zeros(n, np.float32) for f in FIELDS}
    cols["x"], cols["y"], cols["z"] = xyz.T.astype(np.float32)
    for i in range(3):
        cols[f"f_dc_{i}"] = ((rgb[:, i] / 255.0 - 0.5) / SH_C0).astype(np.float32)
        cols[f"scale_{i}"] = np.log(radii).astype(np.float32)
    cols["opacity"][:] = 2.1972246  # inverse-sigmoid(0.9)
    cols["rot_0"][:] = 1.0          # identity quaternion
    out = Path(out_path) if out_path else scene / "splat.ply"
    header = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {n}\n"
              + "".join(f"property float {f}\n" for f in FIELDS) + "end_header\n")
    body = np.stack([cols[f] for f in FIELDS], axis=1).astype("<f4")
    with open(out, "wb") as f:
        f.write(header.encode("ascii")); body.tofile(f)
    print(f"wrote {out} ({n:,} gaussians)")
    return out

if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
```

- [ ] **Step 4: Run tests — expect pass; run on courthouse**

```bash
cd /Users/hempopat/lidar && lingbot-map/.venv/bin/python -m pytest demo-kit/tests/test_splats.py -q
lingbot-map/.venv/bin/python demo-kit/points_to_splats.py scenes/courthouse
```
Expected: `1 passed`; then `wrote .../scenes/courthouse/splat.ply (N gaussians)`.

- [ ] **Step 5: Commit**

```bash
git add demo-kit/points_to_splats.py demo-kit/tests/test_splats.py
git commit -m "feat: naive point-to-gaussian converter with tests"
```

### Task 13: Browser splat viewer

**Files:** Create: `demo-kit/splat_viewer/viewer.html`; download `vendor/` JS (gitignored)

- [ ] **Step 1: Vendor the libraries** (pinned; verify 200s):

```bash
cd /Users/hempopat/lidar/demo-kit/splat_viewer && mkdir -p vendor
curl -fL -o vendor/three.module.js https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js
curl -fL -o vendor/gaussian-splats-3d.module.js https://cdn.jsdelivr.net/npm/@mkkellogg/gaussian-splats-3d@0.4.7/build/gaussian-splats-3d.module.js
ls -la vendor/
```
If a pinned version 404s: check available versions at `https://cdn.jsdelivr.net/npm/@mkkellogg/gaussian-splats-3d/` and pin the latest 0.4.x; three.js version must satisfy that release's peer requirement (see its package.json on jsdelivr).

- [ ] **Step 2: Write viewer.html**

```html
<!doctype html>
<html><head><meta charset="utf-8"><title>Splat Viewer</title>
<style>html,body{margin:0;height:100%;overflow:hidden;background:#000;color:#888;font:12px sans-serif}</style>
<script type="importmap">
{"imports":{"three":"./vendor/three.module.js",
            "@mkkellogg/gaussian-splats-3d":"./vendor/gaussian-splats-3d.module.js"}}
</script></head><body>
<script type="module">
import * as GaussianSplats3D from '@mkkellogg/gaussian-splats-3d';
const file = new URLSearchParams(location.search).get('file');
if (!file) { document.body.textContent = 'usage: viewer.html?file=/scenes/<name>/splat.ply'; }
else {
  const viewer = new GaussianSplats3D.Viewer({
    cameraUp: [0, -1, 0],                 // OpenCV convention: y points down
    initialCameraPosition: [0, 0, -2],
    initialCameraLookAt: [0, 0, 2],
    sphericalHarmonicsDegree: 0,
  });
  viewer.addSplatScene(file, { showLoadingUI: true, progressiveLoad: true })
        .then(() => viewer.start())
        .catch(e => { document.body.textContent = 'load failed: ' + e; });
}
</script></body></html>
```

- [ ] **Step 3: Serve and verify (partial V4)**

```bash
cd /Users/hempopat/lidar && nohup python3 -m http.server 8090 > /dev/null 2>&1 &
curl -s -o /dev/null -w "%{http_code}\n" "http://localhost:8090/demo-kit/splat_viewer/viewer.html"
```
Expected `200`. Open `http://localhost:8090/demo-kit/splat_viewer/viewer.html?file=/scenes/courthouse/splat.ply` (browser or Playwright screenshot → `scenes/courthouse/renders/splat-naive.png`). Expect a fuzzy but recognizable courthouse. Orbit = drag, zoom = scroll. If the scene is upside-down, that's the y-down convention — note the `cameraUp` toggle in README.

- [ ] **Step 4: Commit**

```bash
git add demo-kit/splat_viewer/viewer.html && git commit -m "feat: browser gaussian-splat viewer (vendored three.js + GaussianSplats3D)"
```

### Task 14: Build OpenSplat with Metal

- [ ] **Step 1: Clone and read its macOS instructions** (they take precedence over the commands below if they differ):

```bash
cd /Users/hempopat/lidar && git clone https://github.com/pierotofy/OpenSplat.git
sed -n '1,120p' OpenSplat/README.md | grep -n -A 20 -i "macos"
brew install opencv
```

- [ ] **Step 2: Get libtorch (CPU/Metal build for arm64)**

```bash
cd /Users/hempopat/lidar
curl -fL -o libtorch.zip https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.8.0.zip \
  || curl -fL -o libtorch.zip https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-2.5.1.zip
unzip -q libtorch.zip && rm libtorch.zip && ls libtorch/lib | head -3
```

- [ ] **Step 3: Configure + build** (est. 5–15 min):

```bash
cd /Users/hempopat/lidar/OpenSplat
cmake -B build -DCMAKE_PREFIX_PATH=/Users/hempopat/lidar/libtorch -DGPU_RUNTIME=MPS -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8 2>&1 | tail -5
./build/opensplat --help | head -5
```
Expected: help text prints. **If the build fails** after one honest fix attempt (typical: opencv/cmake path issues — set `-DOpenCV_DIR=$(brew --prefix opencv)/lib/cmake/opencv4`): invoke fallback — Phase B ships with the naive converter only; record the build error verbatim in README-mac.md under "Known limitations" and skip Task 15 Steps 1–2.

### Task 15: Train real splats on the courthouse export (V4)

- [ ] **Step 1: Run OpenSplat on the COLMAP export** (est. 15–45 min on Metal; background):

```bash
cd /Users/hempopat/lidar
mv scenes/courthouse/splat.ply scenes/courthouse/splat-naive.ply   # keep the naive one
nohup OpenSplat/build/opensplat scenes/courthouse/colmap -n 7000 \
  -o scenes/courthouse/splat.ply > scenes/courthouse/opensplat.log 2>&1 &
```
Poll `tail scenes/courthouse/opensplat.log` — expect iteration/loss lines. **If it errors on inputs** (e.g. wants binary COLMAP or different layout): read the first error line; common fixes: images path (`colmap/images` symlink must resolve), or convert text→binary model with `.venv` pycolmap — but prefer fixing our writer's format to what its reader states. One fix attempt, then fallback to naive splats as in Task 14.

- [ ] **Step 2: View the trained splats (V4 gate)**

Open `http://localhost:8090/demo-kit/splat_viewer/viewer.html?file=/scenes/courthouse/splat.ply`, screenshot → `scenes/courthouse/renders/splat-trained.png`. Expected: markedly sharper/denser than the naive version.

- [ ] **Step 3: Commit docs note**

```bash
cd /Users/hempopat/lidar
git add demo-kit/README-mac.md && git commit -m "docs: record OpenSplat build + training outcome (V4)" --allow-empty
```
(Amend README's Phase B section first if anything deviated — e.g. naive-only fallback.)

### Task 16: Offscreen renderer (TDD)

**Files:** Create: `demo-kit/render_scene.py`, `demo-kit/tests/test_render.py`

- [ ] **Step 1: Write the failing test**

```python
# demo-kit/tests/test_render.py
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_predictions import write_ply
from render_scene import render_pointcloud

def test_render_produces_nonblack_png(tmp_path):
    g = np.linspace(-1, 1, 8)
    xyz = np.stack(np.meshgrid(g, g, g), -1).reshape(-1, 3).astype(np.float32)
    rgb = np.full((len(xyz), 3), 200, np.uint8)
    write_ply(tmp_path / "points.ply", xyz, rgb)
    out = render_pointcloud(tmp_path / "points.ply", tmp_path / "r.png", azimuth_deg=30, elevation_deg=-20)
    import cv2
    img = cv2.imread(str(out))
    assert img is not None and img.shape[0] == 720 and img.mean() > 1.0
```

- [ ] **Step 2: Run — expect ImportError**

```bash
cd /Users/hempopat/lidar && lingbot-map/.venv/bin/python -m pytest demo-kit/tests/test_render.py -q
```

- [ ] **Step 3: Implement**

```python
# demo-kit/render_scene.py
"""Headless PNG render of a points.ply via Open3D OffscreenRenderer.
Usage: python render_scene.py <ply> <out.png> [azimuth] [elevation] [distance_factor]"""
import sys
from pathlib import Path
import numpy as np
import open3d as o3d

def render_pointcloud(ply_path, out_png, azimuth_deg=0.0, elevation_deg=-20.0,
                      distance_factor=1.5, width=960, height=720, point_size=2.0):
    pcd = o3d.io.read_point_cloud(str(ply_path))
    if len(pcd.points) == 0:
        raise ValueError(f"empty point cloud: {ply_path}")
    bbox = pcd.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    radius = np.linalg.norm(bbox.get_extent()) * 0.5 * distance_factor + 1e-6
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    eye = center + radius * np.array([np.cos(el) * np.sin(az), np.sin(el), -np.cos(el) * np.cos(az)])
    r = o3d.visualization.rendering.OffscreenRenderer(width, height)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader, mat.point_size = "defaultUnlit", float(point_size)
    r.scene.add_geometry("pcd", pcd, mat)
    r.scene.set_background([0.05, 0.05, 0.08, 1.0])
    r.setup_camera(60.0, center.astype(np.float32), eye.astype(np.float32),
                   np.array([0, -1, 0], np.float32))  # y-down (OpenCV convention)
    img = r.render_to_image()
    out = Path(out_png); out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_image(str(out), img)
    return out

if __name__ == "__main__":
    a = sys.argv
    render_pointcloud(a[1], a[2], float(a[3]) if len(a) > 3 else 0.0,
                      float(a[4]) if len(a) > 4 else -20.0,
                      float(a[5]) if len(a) > 5 else 1.5)
    print(a[2])
```

- [ ] **Step 4: Run tests + a real render**

```bash
cd /Users/hempopat/lidar && lingbot-map/.venv/bin/python -m pytest demo-kit/tests/test_render.py -q
lingbot-map/.venv/bin/python demo-kit/render_scene.py scenes/courthouse/points.ply scenes/courthouse/renders/top.png 0 -60 1.4
```
Expected: `1 passed`; PNG written. (If OffscreenRenderer aborts on this macOS — rare — note it and switch `render_view` in Task 17 to return the error message; interactive viewers still cover viewing.)

- [ ] **Step 5: Commit**

```bash
git add demo-kit/render_scene.py demo-kit/tests/test_render.py
git commit -m "feat: headless open3d point-cloud renderer with test"
```

### Task 17: MCP server + registration (V5)

**Files:** Create: `demo-kit/mcp_server.py`, `.mcp.json`

- [ ] **Step 1: Implement the server** (tools shell out; rendering runs in a subprocess to avoid GL-context/thread issues):

```python
# demo-kit/mcp_server.py
"""Local MCP server exposing the LingBot-Map pipeline.
Run (stdio): .venv python demo-kit/mcp_server.py — registered via ~/lidar/.mcp.json"""
import json, re, socket, subprocess, sys
from pathlib import Path
from mcp.server.fastmcp import FastMCP, Image

ROOT = Path(__file__).resolve().parent.parent
SCENES, KIT = ROOT / "scenes", ROOT / "demo-kit"
PY = str(ROOT / "lingbot-map/.venv/bin/python")
mcp = FastMCP("lingbot-map")

def _scene(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("scene name must be alphanumeric/dash/underscore")
    return SCENES / name

def _run(cmd, timeout, log=None):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout)
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
    if r.returncode != 0:
        raise RuntimeError(f"{Path(str(cmd[0])).name} failed (rc={r.returncode}): "
                           f"{(r.stderr or r.stdout).strip()[-800:]}")
    return r.stdout

@mcp.tool()
def list_scenes() -> str:
    """List reconstructed scenes and which artifacts each has."""
    out = {}
    if SCENES.exists():
        for d in sorted(SCENES.iterdir()):
            if d.is_dir():
                out[d.name] = {a: (d / f).exists() for a, f in
                               [("points", "points.ply"), ("cameras", "transforms.json"),
                                ("splats", "splat.ply"), ("colmap", "colmap/sparse/0/cameras.txt")]}
    return json.dumps(out, indent=2)

@mcp.tool()
def reconstruct(input_path: str, name: str, max_frames: int = 80, device: str = "auto") -> str:
    """Reconstruct a video file or image folder into 3D (points + cameras). ~1-15 min."""
    src = Path(input_path).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"no such input: {src}")
    scene = _scene(name)
    kind = "--video_path" if src.is_file() else "--image_folder"
    _run([KIT / "run_demo.sh", kind, src, "--device", device,
          "--first_k", max_frames, "--num_scale_frames", 2, "--kv_cache_sliding_window", 16,
          "--offload_to_cpu", "--export_dir", scene, "--no_viewer"],
         timeout=3600, log=scene / "log.txt")
    from export_predictions import read_ply  # noqa: import here keeps server start light
    n = len(read_ply(scene / "points.ply")[0])
    return f"Scene '{name}' reconstructed: {n:,} points, artifacts in {scene}"

@mcp.tool()
def make_splats(name: str, mode: str = "naive") -> str:
    """Create gaussian splats for a scene. mode='naive' (seconds) or 'opensplat' (trained, ~30 min)."""
    scene = _scene(name)
    if mode == "opensplat":
        exe = ROOT / "OpenSplat/build/opensplat"
        if not exe.exists():
            raise FileNotFoundError("OpenSplat not built; use mode='naive'")
        _run([exe, scene / "colmap", "-n", 7000, "-o", scene / "splat.ply"],
             timeout=5400, log=scene / "opensplat.log")
    else:
        _run([PY, KIT / "points_to_splats.py", scene], timeout=600)
    return f"splats ready: {scene / 'splat.ply'}"

@mcp.tool()
def render_view(name: str, azimuth_deg: float = 0, elevation_deg: float = -20,
                distance_factor: float = 1.5) -> Image:
    """Render the scene's point cloud from a given angle; returns a PNG image."""
    scene = _scene(name)
    out = scene / "renders" / f"az{int(azimuth_deg)}_el{int(elevation_deg)}.png"
    _run([PY, KIT / "render_scene.py", scene / "points.ply", out,
          azimuth_deg, elevation_deg, distance_factor], timeout=300)
    return Image(path=str(out))

@mcp.tool()
def open_viewer(name: str, kind: str = "splats") -> str:
    """Serve the browser splat viewer for a scene; returns the URL to open."""
    scene = _scene(name)
    if not (scene / "splat.ply").exists():
        _run([PY, KIT / "points_to_splats.py", scene], timeout=600)
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", 8090)) != 0:
            subprocess.Popen([sys.executable, "-m", "http.server", "8090", "-d", str(ROOT)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return (f"http://localhost:8090/demo-kit/splat_viewer/viewer.html"
            f"?file=/scenes/{name}/splat.ply")

if __name__ == "__main__":
    mcp.run()
```

- [ ] **Step 2: Direct-call sanity check (no MCP transport)**

```bash
cd /Users/hempopat/lidar/demo-kit && ../lingbot-map/.venv/bin/python - <<'EOF'
import mcp_server as m
print(m.list_scenes())
print(m.open_viewer("courthouse"))
img = m.render_view("courthouse", azimuth_deg=45)
print("render:", img.path if hasattr(img, "path") else type(img))
EOF
```
Expected: JSON listing with `courthouse`, a viewer URL, a render path. (FastMCP `@mcp.tool()` returns the original function; direct calls work. If not in the installed SDK version, call `m.list_scenes.fn()` style instead — check `type(m.list_scenes)`.)

- [ ] **Step 3: Register project-scoped server**

```bash
cat > /Users/hempopat/lidar/.mcp.json <<'EOF'
{
  "mcpServers": {
    "lingbot-map": {
      "command": "/Users/hempopat/lidar/lingbot-map/.venv/bin/python",
      "args": ["/Users/hempopat/lidar/demo-kit/mcp_server.py"]
    }
  }
}
EOF
```

- [ ] **Step 4: Live V5 verification.** New `.mcp.json` servers load on session start — the user must approve it (Claude Code prompts on next session in this directory). Then, from a Claude Code chat: load the tools via ToolSearch (`select:mcp__lingbot-map__list_scenes,mcp__lingbot-map__render_view`), call `list_scenes`, then `render_view(name="courthouse", azimuth_deg=45)` — expect the PNG to appear in chat. Record outcome in README-mac.md ("MCP" section: tool names + example asks).

- [ ] **Step 5: Commit**

```bash
cd /Users/hempopat/lidar && git add demo-kit/mcp_server.py .mcp.json demo-kit/README-mac.md
git commit -m "feat: FastMCP server (reconstruct/splats/render/viewer) + project registration (V5)"
```

### Task 18: Final verification sweep & wrap-up

- [ ] **Step 1: Run the whole test suite**

```bash
cd /Users/hempopat/lidar && lingbot-map/.venv/bin/python -m pytest demo-kit/tests -q
```
Expected: `6 passed` (4 export + 1 splats + 1 render).

- [ ] **Step 2: Verify V1–V5 evidence exists** — each gate needs an artifact:

```bash
ls scenes/smoke/renders/ scenes/courthouse/renders/ scenes/courthouse/{points.ply,transforms.json,splat.ply} .mcp.json
git -C lingbot-map log --oneline mac-support | head -5
```
Cross-check against the spec's §8 table (V1 smoke viewer, V2 parity output recorded, V3 full scene + video instructions, V4 splat screenshot, V5 MCP round-trip noted in README).

- [ ] **Step 3: Fill any remaining `__` blanks in README-mac.md, final commit**

```bash
git add -A && git commit -m "docs: final verification sweep (V1-V5) for lingbot-map mac demo"
```

- [ ] **Step 4: Invoke superpowers:finishing-a-development-branch** to decide integration/cleanup (note: we're on `main` of our own repo; the skill mainly wraps up the upstream `mac-support` branch and session).
