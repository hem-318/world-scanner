import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_predictions import write_ply
from points_to_splats import convert, read_3dgs_header


def test_convert_produces_valid_3dgs_ply(tmp_path):
    rng = np.random.default_rng(0)
    xyz = rng.random((500, 3)).astype(np.float32)
    rgb = (rng.random((500, 3)) * 255).astype(np.uint8)
    (tmp_path / "s").mkdir()
    write_ply(tmp_path / "s/points.ply", xyz, rgb)
    out = convert(tmp_path / "s")
    names, count = read_3dgs_header(out)
    assert count == 500
    for field in ("x", "f_dc_0", "opacity", "scale_0", "rot_0", "rot_3"):
        assert field in names
    body = np.fromfile(out, dtype=np.float32,
                       offset=out.stat().st_size - count * len(names) * 4)
    body = body.reshape(count, len(names))
    scales = body[:, names.index("scale_0")]
    assert np.isfinite(scales).all() and scales.max() < 0  # log-scale of radii < 1
