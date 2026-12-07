"""HTTP demo contract exercised with a controlled inference worker."""

import json
from pathlib import Path
from threading import Event
import time

import pytest
import trimesh
from PIL import Image

from fastapi.testclient import TestClient

from hold_detection import api
from hold_detection.api_contract import CompletedJob


def test_uploads_queue_and_return_mobile_artifacts(tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_API_REPLAY_ROOT", raising=False)
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.touch()
    root = tmp_path / "runs"
    monkeypatch.setenv("DEMO_SAM_WEIGHTS", str(checkpoint))
    monkeypatch.setenv("DEMO_API_ROOT", str(root))
    monkeypatch.setenv("DEMO_API_TOKEN", "demo-fixture")
    monkeypatch.setenv("DEMO_MAX_PENDING_JOBS", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setenv("DEMO_GPU_DEVICE", "1")
    first_started = Event()
    release_first = Event()

    def inference(command, **kwargs):
        mode = command[command.index("--mode") + 1]
        result = Path(command[command.index("--output") + 1])
        result.mkdir()
        assert Path(command[4]).read_bytes() == b"fixture"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "7"
        assert command[command.index("--device") + 1] == "0"
        wall = {"glb_path": None}
        if mode == "2d":
            first_started.set()
            assert release_first.wait(5)
            capture = result / "capture"
            capture.mkdir(parents=True)
            Image.new("RGB", (320, 480)).save(capture / "frame.jpg")
            (capture / "capture.json").write_text('{"frames":[{"path":"frame.jpg"}]}')
            frame = result / "inference" / "frame"
            frame.mkdir(parents=True)
            (frame / "holds.json").write_text('{"processed_size_wh":[320,480]}')
        else:
            glb = result / "wall_upright.glb"
            glb.write_bytes(b"glTF fixture")
            wall["glb_path"] = str(glb)
        (result / "scene.json").write_text(json.dumps({
            "schema_version": "5.0", "analysis_mode": mode, "wall": wall,
            "units": "meters" if mode == "3d" else "normalized_image",
            "holds": [
                {"id": "A", "position": [0, 0, 0] if mode == "3d" else [0.0, 0.9], "mean_color": [1, 2, 3], "edge_depth_m": None, "height_m": None},
                {"id": "B", "position": [0, 1, 0] if mode == "3d" else [0.0, 0.1]},
                {"id": "U", "position": None},
            ],
            "observations": [{"id": "obs_a", "source_image": str(result / "private.jpg"), "bbox_xyxy": [0, 0, 16, 16]}],
        }))

    monkeypatch.setattr(api.subprocess, "run", inference)
    path = api.PREFIX
    with TestClient(api.create_app(), headers={"Authorization": "Bearer demo-fixture"}) as client:
        try:
            assert client.post(path, headers={"Authorization": "wrong"}).status_code == 401
            wrong = client.post(path, data={"mode": "2d"}, files={"file": ("wall.mov", b"fixture")})
            assert wrong.status_code == 415
            photo = client.post(path, data={"mode": "2d"}, files={"file": ("wall.jpg", b"fixture")})
            assert photo.status_code == 202
            assert first_started.wait(5)
            video = client.post(path, data={"mode": "3d"}, files={"file": ("wall.mov", b"fixture")})
            assert video.status_code == 202
            photo_url = photo.json()["status_url"]
            video_url = video.json()["status_url"]
            assert client.get(photo_url).json()["status"] == "running"
            assert client.get(video_url).json()["status"] == "queued"
            assert client.get(video_url + "/wall.glb").status_code == 404
            selection = {"hold_ids": ["A", "B"], "start_hold_ids": ["A"], "top_hold_id": "B"}
            assert client.post(video_url + "/planner-input", json=selection).status_code == 409
            crowded = client.post(path, data={"mode": "2d"}, files={"file": ("extra.jpg", b"fixture")})
            assert crowded.status_code == 429
        finally:
            release_first.set()

        complete = []
        for url in (photo_url, video_url):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                data = client.get(url).json()
                if data["status"] == "succeeded":
                    complete.append(data)
                    break
                assert data["status"] in {"queued", "running"}
                time.sleep(.01)
            else:
                pytest.fail(f"Analysis {url} did not complete")

        photo_data, video_data = complete
        assert photo_data["result_source"] == video_data["result_source"] == "inference"
        assert photo_data["image"] == {"width": 320, "height": 480, "gravity_available": False}
        assert photo_data["glb_url"] is None
        photo_download = client.get(photo_data["image_url"])
        assert photo_download.headers["content-type"] == "image/jpeg"
        assert photo_download.content[:2] == b"\xff\xd8"
        assert client.get(photo_data["image_url"], headers={"Authorization": ""}).status_code == 401
        assert "source_image" not in photo_data["scene"]["observations"][0]
        assert video_data["scene"]["wall"]["glb_path"] == video_data["glb_url"]
        for data in complete:
            wire = data["scene"]
            assert wire["holds"][0]["edge_depth_m"] is None and wire["holds"][0]["height_m"] is None
            assert wire["holds"][2]["position"] is None
            assert "zero_filled_fields" not in wire
        assert photo_data["scene"]["holds"][0]["position"] == [0.0, 0.9]
        downloaded = client.get(video_data["glb_url"])
        assert downloaded.headers["content-type"] == "model/gltf-binary"
        assert downloaded.content == b"glTF fixture"
        for url, units in ((photo_url, "normalized_image"), (video_url, "meters")):
            planner = client.post(url + "/planner-input", json=selection)
            assert planner.status_code == 200
            route = planner.json()["scene"]
            assert route["units"] == units
            assert route["start_hold_ids"] == ["A"]
            assert route["top_hold_id"] == "B"
            assert [hold["id"] for hold in route["holds"]] == ["A", "B"]
            assert route["holds"][0]["is_start"] is True
            assert route["holds"][0]["mean_color"] == [1, 2, 3]
            assert route["holds"][0]["edge_depth_m"] is None and route["holds"][0]["height_m"] is None
            assert "zero_filled_fields" not in route
            assert route["holds"][1]["is_top"] is route["holds"][1]["is_finish"] is True
            assert len(client.get(url).json()["scene"]["holds"]) == 3
        bad = client.post(video_url + "/planner-input", json={**selection, "hold_ids": ["A", "B", "U"]})
        assert bad.status_code == 422
        assert "no usable 3D coordinates" in bad.json()["detail"]

    with TestClient(api.create_app(), headers={"Authorization": "Bearer demo-fixture"}) as restarted:
        assert restarted.get(video_url).json()["status"] == "succeeded"


def test_replay_returns_saved_artifacts_without_a_gpu(tmp_path, monkeypatch):
    replay = tmp_path / "fixtures"
    monkeypatch.setenv("DEMO_API_REPLAY_ROOT", str(replay))
    monkeypatch.setenv("DEMO_API_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("DEMO_API_TOKEN", "replay-fixture")
    monkeypatch.delenv("DEMO_SAM_WEIGHTS", raising=False)

    def unexpected_inference(*args, **kwargs):
        pytest.fail("Replay must not launch inference")

    monkeypatch.setattr(api.subprocess, "run", unexpected_inference)
    for mode in ("2d", "3d"):
        directory = replay / mode
        directory.mkdir(parents=True)
        (directory / "scene.json").write_text(json.dumps({
            "schema_version": api.SCENE_SCHEMA_VERSION, "analysis_mode": mode,
            "holds": [{"id": "H001"}], "wall": {"glb_path": "/content/colab-only.glb"},
        }))
    image = replay / "2d" / "image.jpg"
    Image.new("RGB", (20, 30)).save(image)
    glb = replay / "3d" / "wall.glb"
    trimesh.creation.box().export(glb)

    def make_job(client, mode, filename, content):
        submitted = client.post(api.PREFIX, data={"mode": mode}, files={"file": (filename, content)})
        assert submitted.status_code == 202
        url = submitted.json()["status_url"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = client.get(url).json()
            if result["status"] in {"succeeded", "failed"}:
                return result
            time.sleep(.01)
        pytest.fail(f"Replay job {url} did not finish")

    with TestClient(api.create_app(), headers={"Authorization": "Bearer replay-fixture"}) as client:
        schema = client.get("/openapi.json", headers={"Authorization": ""}).json()
        paths = schema["paths"]
        assert schema["openapi"].startswith("3.1.")
        assert schema["components"]["securitySchemes"]["DemoBearer"]["scheme"] == "bearer"
        upload = paths[api.PREFIX]["post"]
        assert "multipart/form-data" in upload["requestBody"]["content"]
        assert upload["security"] == [{"DemoBearer": []}]
        status = paths[api.PREFIX + "/{job_id}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        examples = paths[api.PREFIX + "/{job_id}"]["get"]["responses"]["200"]["content"]["application/json"]["examples"]
        for key, mode, unavailable in (("photo2d", "2d", "height_m"), ("wall3d", "3d", "edge_depth_m")):
            example = CompletedJob.model_validate(examples[key]["value"])
            assert example.mode == mode
            assert getattr(example.scene.holds[0], unavailable) is None
            assert "zero_filled_fields" not in examples[key]["value"]["scene"]
        assert set(status["discriminator"]["mapping"]) == {"queued", "running", "failed", "succeeded"}
        for suffix, media_type in (("image.jpg", "image/jpeg"), ("wall.glb", "model/gltf-binary")):
            download = paths[f"{api.PREFIX}/{{job_id}}/{suffix}"]["get"]
            assert download["security"] == [{"DemoBearer": []}]
            assert list(download["responses"]["200"]["content"]) == [media_type]
        assert client.get("/docs").status_code == 200
        assert client.get("/healthz").json() == {
            "status": "ok", "result_source": "replay", "modes": ["2d", "3d"],
        }
        photo = make_job(client, "2d", "image.jpg", image.read_bytes())
        assert photo["status"] == "succeeded"
        assert photo["result_source"] == "replay"
        assert photo["image"] == {"width": 20, "height": 30}
        assert photo["scene"]["holds"] == [{"id": "H001"}]
        assert photo["glb_url"] is None
        assert client.get(photo["image_url"]).content == image.read_bytes()
        mismatch = make_job(client, "2d", "other.jpg", b"other photo")
        assert mismatch["status"] == "failed"
        assert "prepared image.jpg" in mismatch["error"]

        video = make_job(client, "3d", "clip.mp4", b"test upload")
        assert video["status"] == "succeeded"
        assert video["result_source"] == "replay"
        assert video["scene"]["wall"]["glb_path"] == video["glb_url"]
        assert client.get(video["glb_url"], headers={"Authorization": ""}).status_code == 401
        download = client.get(video["glb_url"])
        assert download.headers["content-type"] == "model/gltf-binary"
        assert download.content == glb.read_bytes()

    with TestClient(api.create_app(), headers={"Authorization": "Bearer replay-fixture"}) as restarted:
        assert restarted.get(video["glb_url"]).content == glb.read_bytes()
