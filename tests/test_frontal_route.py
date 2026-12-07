"""Holds picked on the frontal photo reach the planner as 3D holds, offline and through the API."""

import json
from pathlib import Path
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from hold_detection import api
from hold_detection.capture.prepare import prepare_capture
from hold_detection.scene.frontal_match import frontal_planner_input, match_frontal_holds
from hold_detection.scene.route_tools import write_frontal_planner_input, write_planner_input, write_route_picker

FRAME = "frame_00003-abcd"
# The frontal photo's 2D hold centres, as fractions of the photo; the last one is missing from the 3D frame.
CENTRES = [(0.2, 0.8), (0.5, 0.75), (0.35, 0.5), (0.7, 0.45), (0.4, 0.25), (0.6, 0.15), (0.8, 0.3)]
SIZE = 0.06
# The 3D frame is COLMAP's undistorted copy, cropped a little: boxes move by this scale and shift.
SCALE, SHIFT = 1.04, -0.02
CAMERA = {"width": 100, "height": 100, "fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 50.0,
          "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0]}


def box_fields(centre: tuple[float, float], scale: float = 1.0, shift: float = 0.0) -> dict:
    """
    Describe a hold box as the scene does, optionally moved like the undistorted 3D frame.

    Args:
        centre (tuple[float, float]): the box centre as fractions of the photo.
        scale (float): the scale applied to both axes.
        shift (float): the shift applied to both axes.

    Returns:
        dict: position_2d_normalized and size_2d_normalized.
    """
    return {"position_2d_normalized": [centre[0] * scale + shift, centre[1] * scale + shift],
            "size_2d_normalized": [SIZE * scale, SIZE * scale]}


def frontal_scene() -> dict:
    """
    Build the 2D scene of the frontal photo.

    Returns:
        dict: holds f0 to f6, each with its box.
    """
    holds = [{"id": f"f{index}", "position": list(centre), **box_fields(centre), "observation_ids": [f"o{index}"]}
             for index, centre in enumerate(CENTRES)]
    return {"schema_version": "5.0", "analysis_mode": "2d", "units": "normalized_image", "wall": {},
            "holds": holds,
            "observations": [{"id": f"o{index}", "frame_id": "frame_00000-2d", **box_fields(centre)}
                             for index, centre in enumerate(CENTRES)]}


def wall_scene(units: str = "meters") -> dict:
    """
    Build the 3D scene: holds w0 to w6 at the frontal holds, seen in the frontal frame except w6.

    The 3D holds lie on a plane 5 units in front of the frontal camera, so they project to the
    centres of the moved boxes.

    Args:
        units (str): the scene's units.

    Returns:
        dict: the 3D scene, with w5 unmapped (no 3D position) and an extra hold seen elsewhere.
    """
    holds, observations = [], []
    for index, centre in enumerate(CENTRES):
        moved = (centre[0] * SCALE + SHIFT, centre[1] * SCALE + SHIFT)
        position = [(moved[0] * 100 - 50) / 100 * 5, (moved[1] * 100 - 50) / 100 * 5, 5.0]
        mapped = index != 5
        holds.append({"id": f"w{index}", "position": [index, 1.0 + index / 10, 0.0] if mapped else None,
                      "position_3d": position if mapped else None, "observation_ids": [f"w{index}:a", f"w{index}:b"]})
        if index != 6:
            observations.append({"id": f"w{index}:a", "frame_id": FRAME, **box_fields(centre, SCALE, SHIFT)})
        observations.append({"id": f"w{index}:b", "frame_id": "frame_00001-ef01", **box_fields(centre)})
    return {"schema_version": "5.0", "analysis_mode": "3d", "units": units, "up_axis": "y",
            "wall": {"up_orientation": {"source": "photo_gravity"},
                     "reconstruction": {"scale_calibration": {"status": "calibrated", "source": "bolt_grid"}}},
            "holds": holds, "observations": observations,
            "frontal_frame_id": FRAME, "frontal_camera": CAMERA}


def test_frontal_holds_match_by_box_then_by_projection():
    matching = match_frontal_holds(frontal_scene(), wall_scene())
    links = {link["frontal_hold_id"]: (link["hold_id"], link["method"]) for link in matching["hold_map"]}
    assert matching["alignment"]["scale"] == pytest.approx([SCALE, SCALE], abs=1e-3)
    assert matching["alignment"]["offset"] == pytest.approx([SHIFT, SHIFT], abs=1e-3)
    assert {key: value for key, value in links.items() if value[1] == "box"} == {
        f"f{index}": (f"w{index}", "box") for index in (0, 1, 2, 3, 4)}
    # f6 has no box in the 3D frame, but its 3D hold projects into its box; f5's 3D hold has no position.
    assert links["f6"] == ("w6", "projection")
    assert matching["unmatched_frontal_hold_ids"] == ["f5"]

    without_camera = dict(wall_scene(), frontal_camera=None)
    assert match_frontal_holds(frontal_scene(), without_camera)["unmatched_frontal_hold_ids"] == ["f5", "f6"]
    with pytest.raises(ValueError, match="no registered frontal photo"):
        match_frontal_holds(frontal_scene(), dict(wall_scene(), frontal_frame_id=None))


def test_frontal_picks_become_planner_input_with_3d_ids():
    result = frontal_planner_input(frontal_scene(), wall_scene(), ["f0", "f1", "f2", "f5", "f6"], ["f0", "f1"], "f6")
    route = result["scene"]
    assert [hold["id"] for hold in route["holds"]] == ["w0", "w1", "w2", "w6"]
    assert route["start_hold_ids"] == ["w0", "w1"] and route["top_hold_id"] == "w6"
    assert result["unmatched_frontal_hold_ids"] == ["f5"]
    assert result["calibration"] == {"scale_source": "bolt_grid", "up_source": "photo_gravity"}
    with pytest.raises(ValueError, match="not found in 3D: f5"):
        frontal_planner_input(frontal_scene(), wall_scene(), ["f0", "f5"], ["f0"], "f5")
    with pytest.raises(ValueError, match="scale is unknown"):
        frontal_planner_input(frontal_scene(), wall_scene("arbitrary"), ["f0", "f1"], ["f0"], "f1")
    with pytest.raises(ValueError, match="Unknown frontal hold IDs"):
        frontal_planner_input(frontal_scene(), wall_scene(), ["f0", "x"], ["f0"], "x")


def test_sampling_never_drops_the_frontal_photo(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(9):
        Image.new("RGB", (64, 48), (index * 20, 90, 90)).save(photos / f"photo_{index:03d}.jpg")
    Image.new("RGB", (64, 48)).save(photos / "photo_004b.jpg")
    manifest = prepare_capture(photos, tmp_path / "capture", mode="3d", max_frames=4, frontal_photo="photo_004b.jpg")
    sources = [Path(frame["source"]).name for frame in manifest["frames"]]
    assert len(sources) == 4 and "photo_004b.jpg" in sources
    assert [frame.get("frontal", False) for frame in manifest["frames"]] == [name == "photo_004b.jpg" for name in sources]
    with pytest.raises(ValueError, match="frontal photo"):
        prepare_capture(photos, tmp_path / "other", mode="3d", frontal_photo="missing.jpg")


def test_picker_page_and_planner_input_files(tmp_path):
    photo = tmp_path / "frame.jpg"
    Image.new("RGB", (120, 100)).save(photo)
    scene_path = tmp_path / "wall" / "scene.json"
    scene_path.parent.mkdir()
    scene_path.write_text(json.dumps(wall_scene()))
    summary = write_route_picker(scene_path.parent, tmp_path / "pick.html", image=photo)
    assert summary["boxes"] == 6 and summary["pickable"] == 5
    page = (tmp_path / "pick.html").read_text(encoding="utf-8")
    assert '"id": "w0"' in page and "data:image/jpeg;base64," in page and "{{" not in page
    # A 3D page carries the hold records to build the planner input itself; a 2D page doesn't.
    assert 'const ROUTE_BASE = {"schema_version"' in page and '"w5": {' not in page
    frontal_path = tmp_path / "frontal.json"
    frontal_path.write_text(json.dumps(frontal_scene()))
    assert write_route_picker(frontal_path, tmp_path / "pick2d.html", image=photo)["boxes"] == 7
    assert "const ROUTE_BASE = null;" in (tmp_path / "pick2d.html").read_text(encoding="utf-8")

    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"hold_ids": ["w0", "w1", "w2"], "start_hold_ids": ["w0"], "top_hold_id": "w2"}))
    write_planner_input(scene_path, selection, tmp_path / "route.json")
    route = json.loads((tmp_path / "route.json").read_text())
    assert route["start_hold_ids"] == ["w0"] and len(route["holds"]) == 3

    selection.write_text(json.dumps({"hold_ids": ["f0", "f1", "f6"], "start_hold_ids": ["f0"], "top_hold_id": "f1"}))
    result = write_frontal_planner_input(frontal_path, scene_path, selection, tmp_path / "frontal_route.json",
                                         frame="frame_00003")
    # With a frame given, the camera comes from the reconstruction, which this scene lacks, so f6
    # (no box in the frame) can't be matched by projection.
    assert result["unmatched_frontal_hold_ids"] == ["f6"] and result["holds"] == 2
    assert json.loads((tmp_path / "frontal_route.json").read_text())["top_hold_id"] == "w1"


def test_photo_sets_keep_the_frontal_photo_and_match_picks(tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_API_REPLAY_ROOT", raising=False)
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.touch()
    monkeypatch.setenv("DEMO_SAM_WEIGHTS", str(checkpoint))
    monkeypatch.setenv("DEMO_API_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("DEMO_API_TOKEN", "demo-fixture")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def inference(command, **kwargs):
        """Stand in for analyze-wall: check the inputs and write the fixture scenes."""
        mode = command[command.index("--mode") + 1]
        result = Path(command[command.index("--output") + 1])
        result.mkdir()
        if mode == "2d":
            capture = result / "capture"
            capture.mkdir()
            Image.new("RGB", (100, 100)).save(capture / "frame.jpg")
            (capture / "capture.json").write_text('{"frames":[{"path":"frame.jpg","gravity_camera":[0,1,0]}]}')
            frame = result / "inference" / "frame"
            frame.mkdir(parents=True)
            (frame / "holds.json").write_text('{"processed_size_wh":[100,100]}')
            scene = frontal_scene()
        else:
            photos = Path(command[4])
            assert sorted(path.name for path in photos.iterdir()) == ["frontal.jpg", "photo_000.jpg", "photo_001.jpg"]
            assert (photos / "frontal.jpg").read_bytes() == b"frontal photo"
            assert command[command.index("--frontal-photo") + 1] == "frontal.jpg"
            glb = result / "wall_upright.glb"
            glb.write_bytes(b"glTF fixture")
            scene = wall_scene()
            scene["wall"]["glb_path"] = str(glb)
        (result / "scene.json").write_text(json.dumps(scene))

    monkeypatch.setattr(api.subprocess, "run", inference)

    def finished(client, url):
        """Poll a job until it ends."""
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            data = client.get(url).json()
            if data["status"] in {"succeeded", "failed"}:
                return data
            time.sleep(.01)
        pytest.fail(f"Analysis {url} did not finish")

    path = api.PREFIX
    with TestClient(api.create_app(), headers={"Authorization": "Bearer demo-fixture"}) as client:
        closeups = [("photos", ("a.jpg", b"close-up a")), ("photos", ("b.jpg", b"close-up b"))]
        assert client.post(path, data={"mode": "2d"}, files=closeups).status_code == 422
        assert client.post(path, data={"mode": "3d", "frontal_analysis_id": "6f1c1b9e-0000-4000-8000-000000000000"},
                           files=closeups).status_code == 422
        frontal = client.post(path, data={"mode": "2d"}, files={"file": ("front.jpg", b"frontal photo")}).json()
        photo = finished(client, frontal["status_url"])
        assert photo["image"] == {"width": 100, "height": 100, "gravity_available": True}

        submitted = client.post(path, data={"mode": "3d", "frontal_analysis_id": frontal["id"]}, files=closeups)
        assert submitted.status_code == 202
        wall = finished(client, submitted.json()["status_url"])
        assert wall["status"] == "succeeded" and wall["frontal_analysis_id"] == frontal["id"]
        assert wall["scene"]["frontal_frame_id"] == FRAME

        url = submitted.json()["status_url"] + "/frontal-planner-input"
        planned = client.post(url, json={"hold_ids": ["f0", "f1", "f5"], "start_hold_ids": ["f0"], "top_hold_id": "f1"})
        assert planned.status_code == 200
        body = planned.json()
        assert [hold["id"] for hold in body["scene"]["holds"]] == ["w0", "w1"]
        assert body["hold_map"][0] == {"frontal_hold_id": "f0", "hold_id": "w0", "method": "box", "iou": pytest.approx(1, abs=0.01)}
        assert body["unmatched_frontal_hold_ids"] == ["f5"]
        assert body["calibration"] == {"scale_source": "bolt_grid", "up_source": "photo_gravity"}
        assert body["result_source"] == "inference"
        missing = client.post(url, json={"hold_ids": ["f0", "f5"], "start_hold_ids": ["f0"], "top_hold_id": "f5"})
        assert missing.status_code == 422 and "f5" in missing.json()["detail"]
        assert client.post(frontal["status_url"] + "/frontal-planner-input",
                           json={"hold_ids": ["f0", "f1"], "start_hold_ids": ["f0"], "top_hold_id": "f1"}).status_code == 422
