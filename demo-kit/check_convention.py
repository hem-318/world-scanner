"""Verify the exported pose convention against the model's own world_points.

For each probe frame, unproject its depth map through the stored pose (and through
the inverted pose) and measure nearest-neighbor distance to the exported point
cloud (which is built from the model's world_points output). The correct
convention reproduces the cloud; the wrong one drifts as the camera moves.

Usage: python check_convention.py <scene_dir>   (needs debug_frames.npz + points.ply)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from export_predictions import read_ply, unproject


def median_dists(scene_dir, invert, probes=3):
    scene = Path(scene_dir)
    t = json.loads((scene / "transforms.json").read_text())
    d = np.load(scene / "debug_frames.npz")
    K = np.array([[t["fl_x"], 0, t["cx"]], [0, t["fl_y"], t["cy"]], [0, 0, 1]])
    xyz, _ = read_ply(scene / "points.ply")
    sub = xyz[np.random.default_rng(0).choice(len(xyz), min(100_000, len(xyz)), replace=False)]
    tree = cKDTree(sub)
    n = len(d["depth"])
    rng = np.random.default_rng(1)
    errs = []
    for i in np.linspace(0, n - 1, probes).astype(int):
        pose = np.linalg.inv(d["poses"][i]) if invert else d["poses"][i]
        pts = unproject(d["depth"][i].astype(np.float64), K, pose)
        sel = rng.choice(len(pts), min(3000, len(pts)), replace=False)
        dist, _ = tree.query(pts[sel], k=1)
        errs.append(float(np.median(dist)))
    return errs


if __name__ == "__main__":
    scene = sys.argv[1]
    ok = median_dists(scene, invert=False)
    bad = median_dists(scene, invert=True)
    # Skip frame 0 (identity pose: both conventions coincide); compare the rest.
    correct = sum(ok[1:]) <= sum(bad[1:])
    print(f"unproject-vs-world_points median dists  as-exported={[f'{e:.4f}' for e in ok]}  "
          f"inverted={[f'{e:.4f}' for e in bad]}")
    print("verdict: exported poses are c2w (correct)" if correct
          else "verdict: INVERTED — exporter convention is wrong!")
    sys.exit(0 if correct else 1)
