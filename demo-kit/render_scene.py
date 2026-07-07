"""Headless PNG render of a points.ply — pure-numpy point rasterizer.

(Open3D's OffscreenRenderer raises "EGL Headless is not supported" on macOS
wheels, so this uses a simple pinhole projection + z-buffer instead: no GL
context, safe to call from subprocesses/servers.)

Usage: python render_scene.py <ply> <out.png> [azimuth] [elevation] [distance_factor]
"""
import sys
from pathlib import Path

import numpy as np
import cv2

from export_predictions import read_ply


def _look_at(eye, center, world_up):
    fwd = center - eye
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    right = np.cross(fwd, world_up)
    right = right / (np.linalg.norm(right) + 1e-12)
    up = np.cross(fwd, right)  # screen-down direction in OpenCV convention
    R = np.stack([right, up, fwd])          # rows: x right, y down, z forward
    t = -R @ eye
    return R, t


def render_pointcloud(ply_path, out_png, azimuth_deg=0.0, elevation_deg=-20.0,
                      distance_factor=1.5, width=960, height=720, point_size=2):
    xyz, rgb = read_ply(ply_path)
    if len(xyz) == 0:
        raise ValueError(f"empty point cloud: {ply_path}")
    lo, hi = xyz.min(0), xyz.max(0)
    center = (lo + hi) / 2.0
    radius = np.linalg.norm(hi - lo) * 0.5 * distance_factor + 1e-6
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    # y-down world (OpenCV convention): negative elevation looks from above
    eye = center + radius * np.array([np.cos(el) * np.sin(az),
                                      np.sin(el),
                                      -np.cos(el) * np.cos(az)])
    R, t = _look_at(eye, center, world_up=np.array([0.0, -1.0, 0.0]))
    cam = xyz.astype(np.float64) @ R.T + t
    near = radius * 1e-3
    vis = cam[:, 2] > near
    cam, col = cam[vis], rgb[vis]
    fy = 0.5 * height / np.tan(np.radians(60.0) / 2.0)   # 60° vertical FOV
    u = (fy * cam[:, 0] / cam[:, 2] + width / 2.0).astype(np.int32)
    v = (fy * cam[:, 1] / cam[:, 2] + height / 2.0).astype(np.int32)
    inb = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z, col = u[inb], v[inb], cam[inb, 2], col[inb]
    order = np.argsort(-z)                                # paint far -> near
    u, v, col = u[order], v[order], col[order]
    img = np.full((height, width, 3), (20, 13, 13), np.uint8)  # BGR dark bg
    s = max(1, int(point_size))
    for du in range(s):
        for dv in range(s):
            uu = np.clip(u + du, 0, width - 1)
            vv = np.clip(v + dv, 0, height - 1)
            img[vv, uu] = col[:, ::-1]                    # RGB -> BGR
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


if __name__ == "__main__":
    a = sys.argv
    render_pointcloud(a[1], a[2], float(a[3]) if len(a) > 3 else 0.0,
                      float(a[4]) if len(a) > 4 else -20.0,
                      float(a[5]) if len(a) > 5 else 1.5)
    print(a[2])
