"""Compare two exported runs (CPU vs MPS): pose trajectory RMSE + cloud bbox ratio.

Usage: python compare_runs.py <scene_dir_a> <scene_dir_b>
"""
import json
import sys
from pathlib import Path

import numpy as np

from export_predictions import read_ply


def load(scene):
    t = json.loads((Path(scene) / "transforms.json").read_text())
    M = np.array([f["transform_matrix"] for f in t["frames"]])
    xyz, _ = read_ply(Path(scene) / "points.ply")
    return M[:, :3, 3], xyz


a, b = sys.argv[1], sys.argv[2]
ta, xa = load(a)
tb, xb = load(b)
extent = np.linalg.norm(ta.max(0) - ta.min(0)) + 1e-9
rmse = float(np.sqrt(((ta - tb) ** 2).sum(1).mean()))
ratio = np.linalg.norm(xa.max(0) - xa.min(0)) / (np.linalg.norm(xb.max(0) - xb.min(0)) + 1e-9)
ok = rmse < 0.05 * extent and 0.9 < ratio < 1.1
print(f"traj RMSE {rmse:.5f} ({100 * rmse / extent:.1f}% of extent), bbox ratio {ratio:.3f} -> "
      f"{'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
