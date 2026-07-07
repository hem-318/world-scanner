"""Decide whether exported poses were c2w or w2c: unproject two overlapping frames'
depths under each interpretation; the correct one aligns the two clouds in world space.

Usage: python check_convention.py <scene_dir>   (needs debug_frames.npz from export)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from export_predictions import unproject


def score(scene_dir, invert):
    t = json.loads((Path(scene_dir) / "transforms.json").read_text())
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
    as_is, inverted = score(scene, False), score(scene, True)
    # export_scene already stored c2w in debug_frames.npz, so "as_is" should win
    verdict = "c2w as exported (correct)" if as_is <= inverted else "INVERTED — exporter convention is wrong!"
    print(f"median NN dist  as-exported={as_is:.4f}  inverted={inverted:.4f}  ->  {verdict}")
    sys.exit(0 if as_is <= inverted else 1)
