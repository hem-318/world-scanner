"""Instant point-cloud -> 3D Gaussian Splatting PLY (no training). Fuzzy but always works.

Usage: python points_to_splats.py <scene_dir with points.ply> [out.ply]
"""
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
        f.write(header.encode("ascii"))
        body.tofile(f)
    print(f"wrote {out} ({n:,} gaussians)")
    return out


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
