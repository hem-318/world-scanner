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
    out = render_pointcloud(tmp_path / "points.ply", tmp_path / "r.png",
                            azimuth_deg=30, elevation_deg=-20)
    import cv2
    img = cv2.imread(str(out))
    assert img is not None and img.shape[0] == 720 and img.mean() > 1.0
