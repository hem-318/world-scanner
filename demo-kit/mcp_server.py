"""Local MCP server exposing the LingBot-Map pipeline.

Run (stdio): lingbot-map/.venv/bin/python demo-kit/mcp_server.py
Registered for Claude Code via ~/lidar/.mcp.json.
"""
import json
import re
import socket
import subprocess
import sys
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
    """Reconstruct a video file or image folder into 3D (points + cameras). Takes ~1-15 min."""
    src = Path(input_path).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"no such input: {src}")
    scene = _scene(name)
    kind = "--video_path" if src.is_file() else "--image_folder"
    _run([KIT / "run_demo.sh", kind, src, "--device", device,
          "--first_k", max_frames, "--num_scale_frames", 2, "--kv_cache_sliding_window", 16,
          "--offload_to_cpu", "--export_dir", scene, "--no_viewer"],
         timeout=3600, log=scene / "log.txt")
    from export_predictions import read_ply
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
        # CPU-only build: ~13 s/step on this machine — use mode='naive' unless you
        # have hours; rebuild with -DGPU_RUNTIME=MPS (needs Xcode) for Metal speed.
        _run([exe, scene, "--cpu", "-n", 2000, "-o", scene / "splat.ply"],
             timeout=8 * 3600, log=scene / "opensplat.log")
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
