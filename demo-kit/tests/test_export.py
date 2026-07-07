import json
import sys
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


def test_export_accepts_batched_5d_images(tmp_path):
    # --offload_to_cpu leaves images as (1, S, 3, H, W); exporter must squeeze it
    pred, images = synthetic_pred()
    export_scene(pred, images[None], tmp_path, conf_threshold=1.0, poses_are_w2c=False)
    xyz, _ = read_ply(tmp_path / "points.ply")
    assert xyz.shape == (12, 3)
