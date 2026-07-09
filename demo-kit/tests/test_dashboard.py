import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard.app import unique_scene_name, parse_progress, scene_summary


def test_unique_scene_name_sanitizes_and_dedupes(tmp_path):
    (tmp_path / "my-flight").mkdir()
    assert unique_scene_name("My Flight!!.MP4", tmp_path) == "my-flight-2"
    assert unique_scene_name("室内 walk.mov", tmp_path) == "walk"
    assert unique_scene_name("....", tmp_path) == "scene"


def test_parse_progress_phases():
    assert parse_progress("Extracting frames:  40%|██| 120/300")["phase"] == "extracting"
    p = parse_progress("Streaming inference:  25%|██▌ | 20/80 [03:40<11:00, 11.0s/it]")
    assert p["phase"] == "reconstructing" and p["done"] == 20 and p["total"] == 80
    assert parse_progress("Exported 1,441,603 points, 12 cameras -> /x")["phase"] == "finishing"
    assert parse_progress("random line")["phase"] == "starting"


def test_scene_summary_lists_artifacts(tmp_path):
    s = tmp_path / "demo"
    (s / "images").mkdir(parents=True)
    (s / "points.ply").write_bytes(b"x")
    (s / "images/frame_00000.png").write_bytes(b"x")
    info = scene_summary(s)
    assert info["name"] == "demo" and info["points"] and not info["splats"]
    assert info["thumb"] == "/scenes/demo/images/frame_00000.png"
