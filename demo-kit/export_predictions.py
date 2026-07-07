"""Export LingBot-Map predictions: points.ply, transforms.json (nerfstudio, OpenGL c2w),
COLMAP text model (OpenCV w2c), and the preprocessed frames as PNGs.

Upstream demo.py postprocess() converts poses to c2w (S,3,4) under the key
'extrinsic' and provides 'intrinsic' (S,3,3), 'world_points' (S,H,W,3) and
matching confidences — normalize_predictions() maps these (and likely variants)
onto canonical names so this module survives upstream renames.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import cv2

CANDIDATE_KEYS = {
    "poses_c2w": ("extrinsic", "extrinsics", "camera_poses", "poses", "c2w", "cam_to_world"),
    "depth": ("depth", "depths", "depth_map", "depth_maps"),
    "conf": ("world_points_conf", "depth_conf", "conf", "confidence", "depth_confidence"),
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
        pad = np.zeros(poses.shape[:-2] + (1, 4))
        pad[..., 0, 3] = 1.0
        poses = np.concatenate([poses, pad], axis=-2)
    return poses


def _images_hwc_uint8(images):
    im = _np(images)
    while im.ndim > 4 and im.shape[0] == 1:    # (1,N,3,H,W) from --offload_to_cpu
        im = im[0]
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
        f.write(header.encode("ascii"))
        arr.tofile(f)


def read_ply(path):
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    n = int([l for l in data[:end].decode().splitlines()
             if l.startswith("element vertex")][0].split()[-1])
    arr = np.frombuffer(data[end:], dtype=np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)]), count=n)
    return arr["xyz"].copy(), arr["rgb"].copy()


def rotmat2qvec(R):
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R, dtype=np.float64).flat
    K = np.array([[Rxx - Ryy - Rzz, 0, 0, 0],
                  [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                  [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                  [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    vals, vecs = np.linalg.eigh(K)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return q * (1 if q[0] >= 0 else -1)


def export_scene(pred, images, out_dir, conf_threshold=1.0, poses_are_w2c=False,
                 max_colmap_points=200_000):
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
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
    conf = p.get("conf")
    if conf is None:
        conf = np.full((N, H, W), np.inf)
    depth = p.get("depth")
    all_xyz, all_rgb = [], []
    for i in range(N):
        cv2.imwrite(str(out / "images" / f"frame_{i:05d}.png"), im[i][:, :, ::-1])
        if "points" in p:
            pts = p["points"][i].reshape(-1, 3)
        else:
            pts = unproject(depth[i].astype(np.float64), Ks[i], poses[i])
        keep = conf[i].reshape(-1) >= conf_threshold
        if depth is not None:
            keep &= depth[i].reshape(-1) > 0
        all_xyz.append(pts[keep])
        all_rgb.append(im[i].reshape(-1, 3)[keep])
    xyz, rgb = np.concatenate(all_xyz), np.concatenate(all_rgb)
    write_ply(out / "points.ply", xyz, rgb)

    K0 = Ks[0]
    flip = np.diag([1.0, -1.0, -1.0, 1.0])                # OpenCV -> OpenGL camera axes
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
            w2c = np.linalg.inv(poses[i])
            q, t = rotmat2qvec(w2c[:3, :3]), w2c[:3, 3]
            f.write(f"{i+1} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} 1 frame_{i:05d}.png\n\n")
    idx = np.random.default_rng(0).choice(len(xyz), min(max_colmap_points, len(xyz)), replace=False)
    with open(out / "colmap/sparse/0/points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for j, k in enumerate(idx):
            f.write(f"{j+1} {xyz[k,0]} {xyz[k,1]} {xyz[k,2]} {rgb[k,0]} {rgb[k,1]} {rgb[k,2]} 0.0\n")
    images_link = out / "colmap/images"
    if not images_link.exists():
        images_link.symlink_to(Path("..") / "images")

    # kept for parity/convention checks (compare_runs.py, check_convention.py)
    np.savez(out / "debug_frames.npz", poses=poses,
             depth=depth if depth is not None else np.zeros(1))
    print(f"Exported {len(xyz):,} points, {N} cameras -> {out}")
