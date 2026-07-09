"""World Scanner — opinionated local dashboard for LingBot-Map.

Run: lingbot-map/.venv/bin/python -m uvicorn dashboard.app:app --port 8100
(from demo-kit/, or use demo-kit/run_dashboard.sh)

Uploads land in ~/lidar/uploads, reconstructions in ~/lidar/scenes/<name>.
One worker thread processes jobs FIFO on CPU (the verified backend for this
16 GB machine); naive splats auto-generate so every scene is instantly viewable.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import unicodedata
from pathlib import Path

from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[2]          # ~/lidar
KIT = ROOT / "demo-kit"
SCENES = ROOT / "scenes"
UPLOADS = ROOT / "uploads"
PY = str(ROOT / "lingbot-map/.venv/bin/python")

PRESETS = {
    # fps: sampled frames per second of footage; drones move fast -> denser sampling
    "drone": ["--fps", "6", "--first_k", "100"],
    "walkthrough": ["--fps", "4", "--first_k", "80"],
}
COMMON_FLAGS = ["--device", "cpu", "--num_scale_frames", "2",
                "--kv_cache_sliding_window", "16", "--offload_to_cpu", "--no_viewer"]

app = FastAPI(title="World Scanner")


@app.middleware("http")
async def coop_coep(request, call_next):
    # Cross-origin isolation lets the splat viewer use SharedArrayBuffer workers.
    resp = await call_next(request)
    resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    resp.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return resp

# ── helpers ──────────────────────────────────────────────────────────────────

def unique_scene_name(filename: str, scenes_dir: Path) -> str:
    stem = Path(filename).stem
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode()
    stem = re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-").lower() or "scene"
    name, i = stem, 1
    while (scenes_dir / name).exists():
        i += 1
        name = f"{stem}-{i}"
    return name


def parse_progress(line: str) -> dict:
    """Map a run-log line to a job phase + counters."""
    if "Extracting frames" in line:
        return {"phase": "extracting"}
    m = re.search(r"Streaming inference:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)", line)
    if m:
        return {"phase": "reconstructing", "done": int(m.group(1)), "total": int(m.group(2))}
    if line.startswith("Exported") or "Moving results" in line:
        return {"phase": "finishing"}
    return {"phase": "starting"}


def scene_summary(scene_dir: Path) -> dict:
    name = scene_dir.name
    thumb = scene_dir / "images/frame_00000.png"
    n_frames = len(list((scene_dir / "images").glob("*.png"))) if (scene_dir / "images").exists() else 0
    return {
        "name": name,
        "points": (scene_dir / "points.ply").exists(),
        "splats": (scene_dir / "splat.ply").exists(),
        "cameras": (scene_dir / "transforms.json").exists(),
        "frames": n_frames,
        "thumb": f"/scenes/{name}/images/frame_00000.png" if thumb.exists() else None,
    }


# ── job queue (single worker: 16 GB machine, one CPU inference at a time) ────

JOBS: dict[str, dict] = {}
_QUEUE: list[str] = []
_LOCK = threading.Lock()


def _log_tail_progress(job):
    log = Path(job["log"])
    if not log.exists():
        return
    for line in log.read_text(errors="ignore").splitlines()[::-1]:
        p = parse_progress(line.rsplit("\r", 1)[-1])
        if p["phase"] != "starting":
            job.update(p)
            return


def _run_job(job_id: str):
    job = JOBS[job_id]
    job["phase"], job["started"] = "starting", time.time()
    scene = SCENES / job["scene"]
    log_path = scene / "job.log"
    scene.mkdir(parents=True, exist_ok=True)
    job["log"] = str(log_path)
    cmd = ([str(KIT / "run_demo.sh")] + list(job["input_args"]) + PRESETS[job["preset"]]
           + COMMON_FLAGS + ["--export_dir", str(scene)])
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
    job["pid"] = proc.pid
    while proc.poll() is None:
        _log_tail_progress(job)
        time.sleep(2)
    if proc.returncode != 0 or not (scene / "points.ply").exists():
        job["phase"] = "failed"
        tail = Path(job["log"]).read_text(errors="ignore").splitlines()[-6:]
        job["error"] = "\n".join(tail)
        return
    job["phase"] = "splatting"
    subprocess.run([PY, str(KIT / "points_to_splats.py"), str(scene)],
                   capture_output=True, timeout=600)
    job["phase"], job["finished"] = "done", time.time()


def _worker():
    while True:
        with _LOCK:
            job_id = _QUEUE.pop(0) if _QUEUE else None
        if job_id:
            try:
                _run_job(job_id)
            except Exception as e:  # job must never kill the worker
                JOBS[job_id]["phase"] = "failed"
                JOBS[job_id]["error"] = repr(e)
        else:
            time.sleep(1)


threading.Thread(target=_worker, daemon=True).start()

# ── API ──────────────────────────────────────────────────────────────────────

@app.get("/api/scenes")
def api_scenes():
    if not SCENES.exists():
        return []
    return [scene_summary(d) for d in sorted(SCENES.iterdir())
            if d.is_dir() and not d.name.startswith(".")]


@app.get("/api/jobs")
def api_jobs():
    out = []
    for jid, j in JOBS.items():
        row = {k: j.get(k) for k in ("scene", "preset", "phase", "done", "total", "error")}
        row["id"] = jid
        if j.get("phase") == "reconstructing" and j.get("done"):
            rate = (time.time() - j["started"]) / max(1, j["done"])
            row["eta_s"] = int(rate * (j.get("total", 0) - j["done"]))
        out.append(row)
    return out


@app.post("/api/upload")
async def api_upload(file: UploadFile, preset: str = Form("drone")):
    if preset not in PRESETS:
        raise HTTPException(400, f"preset must be one of {sorted(PRESETS)}")
    UPLOADS.mkdir(exist_ok=True)
    name = unique_scene_name(file.filename or "video.mp4", SCENES)
    dest = UPLOADS / f"{name}{Path(file.filename or 'v.mp4').suffix.lower()}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    job_id = f"job-{int(time.time()*1000)}"
    JOBS[job_id] = {"scene": name, "preset": preset, "phase": "queued",
                    "input_args": ["--video_path", str(dest)]}
    with _LOCK:
        _QUEUE.append(job_id)
    return {"job": job_id, "scene": name}


@app.post("/api/scenes/{name}/hq_splats")
def api_hq_splats(name: str):
    scene = SCENES / name
    exe = ROOT / "OpenSplat/build/opensplat"
    if not (scene / "transforms.json").exists():
        raise HTTPException(404, "scene has no camera export")
    if not exe.exists():
        raise HTTPException(501, "OpenSplat not built on this machine")
    job_id = f"hq-{name}-{int(time.time())}"

    def run():
        JOBS[job_id]["phase"] = "training"
        # NOTE: current build is CPU-only (~13 s/step measured on this M1 Pro —
        # hours-scale). Install Xcode + rebuild with -DGPU_RUNTIME=MPS for Metal.
        r = subprocess.run([str(exe), str(scene), "--cpu", "-n", "2000",
                            "-o", str(scene / "splat.ply")],
                           capture_output=True, text=True, timeout=8 * 3600)
        JOBS[job_id]["phase"] = "done" if r.returncode == 0 else "failed"
        if r.returncode != 0:
            JOBS[job_id]["error"] = (r.stderr or r.stdout)[-500:]

    JOBS[job_id] = {"scene": name, "preset": "hq-splats", "phase": "queued"}
    threading.Thread(target=run, daemon=True).start()
    return {"job": job_id}


# ── static: scenes (ply/json/png), viewers, UI ───────────────────────────────

for _d in (SCENES, KIT / "splat_viewer", KIT / "dashboard/ui"):
    _d.mkdir(parents=True, exist_ok=True)
app.mount("/scenes", StaticFiles(directory=str(SCENES)), name="scenes")
app.mount("/splat_viewer", StaticFiles(directory=str(KIT / "splat_viewer")), name="splat_viewer")
app.mount("/ui", StaticFiles(directory=str(KIT / "dashboard/ui")), name="ui")


@app.get("/")
def index():
    return FileResponse(str(KIT / "dashboard/ui/index.html"))
