"""SAM 3 is loaded once per analysis, or once per service through the SAM 3 server."""

import json
import os
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from hold_detection import api
from hold_detection.capture.prepare import prepare_capture
from hold_detection.perception import sam3_server, segmentation
from hold_detection.perception.geometry import Detection
from hold_detection.perception.inference import run_inference
from hold_detection.perception.sam3_server import SERVER_ENV, find_server, read_state


class Detector:
    """A stand-in for SAM 3 that finds one hold per image."""

    def detect(self, image, **settings):
        """
        Return one fixed detection.

        Args:
            image (PIL.Image.Image): the frame.
            **settings: detector settings, ignored.

        Returns:
            list[Detection]: one hold.
        """
        return [Detection((2, 2, 9, 9), 0.9, "hold", label_is_type=False)]


def three_frame_capture(tmp_path):
    """
    Prepare a three-photo 3D capture and the reconstruction record that segmentation reads.

    Args:
        tmp_path (Path): the test's temporary directory.

    Returns:
        tuple[Path, Path, Path]: the capture directory, reconstruction.json and SAM 3 weights.
    """
    photos = tmp_path / "photos"
    photos.mkdir()
    for name, color in [("a.jpg", "red"), ("b.jpg", "green"), ("c.jpg", "blue")]:
        Image.new("RGB", (20, 20), color).save(photos / name)
    capture = tmp_path / "capture"
    manifest = prepare_capture(photos, capture, mode="3d")
    reconstruction = tmp_path / "reconstruction.json"
    reconstruction.write_text(json.dumps({"image_source": manifest["image_source"]}))
    weights = tmp_path / "sam3.pt"
    weights.write_bytes(b"external model fixture")
    return capture, reconstruction, weights


def test_one_analysis_loads_sam3_once_for_all_frames(tmp_path, monkeypatch):
    capture, reconstruction, weights = three_frame_capture(tmp_path)
    loads, frames = [], []

    class Segmenter:
        def __init__(self, weights_path, device, weights_sha256=None):
            loads.append(weights_path)

        def segment(self, source, index, output, confidence):
            frames.append(index)
            run_inference(Path(source), Path(output), Detector(), start=index, limit=1, finalize=False)

    monkeypatch.setattr(segmentation, "FrameSegmenter", Segmenter)
    run = tmp_path / "run"
    segmentation.segment_capture(capture, run, reconstruction, sam_weights=weights)
    assert len(loads) == 1 and frames == [0, 1, 2]
    assert len(list((run / "inference").glob("*/holds.json"))) == 3
    assert all((run / "logs" / f"sam3_{index:05d}.log").is_file() for index in range(3))


class ServerSegmenter:
    """A stand-in for the server's loaded model that records the frames it segments."""

    calls = []

    def __init__(self, weights, device="0", threads=4, weights_sha256=None):
        """
        Pretend to load SAM 3.

        Args:
            weights (Path): the checkpoint path.
            device (str): ignored.
            threads (int): ignored.
            weights_sha256 (str | None): ignored.

        Returns:
            None
        """
        self.weights = Path(weights).resolve()
        self.sha256 = "server-checkpoint-digest"

    def segment(self, source, index, output, confidence, prompts):
        """
        Segment one frame with the stand-in detector, failing for frame 2 when asked to.

        Args:
            source (str): the image folder.
            index (int): the frame position.
            output (str): the batch directory.
            confidence (float): the score threshold.
            prompts (list[list[str]]): the text prompts.

        Returns:
            None
        """
        ServerSegmenter.calls.append((index, [tuple(prompt) for prompt in prompts]))
        print(f"server segmented frame {index}")
        if index == 2 and confidence > 0.9:
            raise RuntimeError("simulated CUDA failure")
        run_inference(Path(source), Path(output), Detector(), start=index, limit=1, finalize=False)

    def release_cache(self):
        """
        Do nothing; there is no GPU cache in tests.

        Returns:
            None
        """


def start_server(directory, weights, monkeypatch):
    """
    Run the SAM 3 server in a background thread with the stand-in model.

    Args:
        directory (Path): the server directory.
        weights (Path): the checkpoint path the server reports.
        monkeypatch (pytest.MonkeyPatch): the pytest patcher.

    Returns:
        None
    """
    ServerSegmenter.calls = []
    monkeypatch.setattr(sam3_server, "FrameSegmenter", ServerSegmenter)
    threading.Thread(target=sam3_server.serve, args=(directory, weights), daemon=True).start()
    deadline = time.monotonic() + 10
    while (read_state(directory) or {}).get("status") != "ready":
        assert time.monotonic() < deadline, "The SAM 3 server did not become ready"
        time.sleep(0.05)


def test_analyses_send_frames_to_a_running_sam3_server(tmp_path, monkeypatch):
    capture, reconstruction, weights = three_frame_capture(tmp_path)
    directory = tmp_path / "sam3"
    start_server(directory, weights, monkeypatch)
    monkeypatch.setenv(SERVER_ENV, str(directory))

    def local_model(*args, **kwargs):
        raise AssertionError("SAM 3 must not load in the analysis while a server is running")

    monkeypatch.setattr(segmentation, "FrameSegmenter", local_model)
    run = tmp_path / "run"
    segmentation.segment_capture(capture, run, reconstruction, sam_weights=weights)
    assert [index for index, _ in ServerSegmenter.calls] == [0, 1, 2]
    assert ServerSegmenter.calls[0][1] == sam3_server.PROMPTS
    settings = json.loads((run / "analysis_settings.json").read_text())
    assert settings["sam_sha256"] == "server-checkpoint-digest"
    assert "server segmented frame 1" in (run / "logs/sam3_00001.log").read_text()
    assert len(list((run / "inference").glob("*/holds.json"))) == 3

    failed = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="SAM3 failed for frame_00002"):
        segmentation.segment_capture(capture, failed, reconstruction, sam_weights=weights, confidence=0.95)
    assert "simulated CUDA failure" in (failed / "logs/sam3_00002.log").read_text()
    assert (failed / "frame_batches/frame_00001/summary.json").is_file()


def test_a_missing_failed_or_stale_server_means_loading_sam3_locally(tmp_path, monkeypatch):
    weights = tmp_path / "sam3.pt"
    weights.write_bytes(b"external model fixture")
    directory = tmp_path / "sam3"
    directory.mkdir()
    assert find_server(weights) is None
    monkeypatch.setenv(SERVER_ENV, str(directory))
    assert find_server(weights) is None
    sam3_server.write_state(directory, "failed", error="CUDA out of memory")
    assert find_server(weights) is None
    state = json.loads((directory / "state.json").read_text())
    (directory / "state.json").write_text(json.dumps(dict(state, status="ready", process_start="0")))
    assert read_state(directory) is None and find_server(weights) is None
    sam3_server.write_state(directory, "loading", weights=str(weights))
    stop = tmp_path / "STOP_REQUESTED"
    stop.touch()
    assert find_server(weights, stop_file=stop) is None
    stop.unlink()
    assert find_server(weights, timeout=0.2) is None


def test_the_api_runs_one_sam3_server_and_points_analyses_to_it(tmp_path, monkeypatch):
    checkpoint = tmp_path / "sam3.pt"
    checkpoint.touch()
    monkeypatch.delenv("DEMO_API_REPLAY_ROOT", raising=False)
    monkeypatch.setenv("DEMO_SAM_WEIGHTS", str(checkpoint))
    monkeypatch.setenv("DEMO_API_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("DEMO_API_TOKEN", "demo-fixture")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv(SERVER_ENV, str(tmp_path / "runs/.sam3"))
    started = []

    class Process:
        def __init__(self, command, env, **kwargs):
            started.append({"command": command, "env": env, "stopped": False})

        def terminate(self):
            started[-1]["stopped"] = True

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(api.subprocess, "Popen", Process)
    with TestClient(api.create_app()) as client:
        assert client.get("/healthz").json()["status"] == "ok"
        assert len(started) == 1 and not started[0]["stopped"]
    command, env = started[0]["command"], started[0]["env"]
    assert command[1:3] == ["-m", "hold_detection.perception.sam3_server"]
    assert command[command.index("--weights") + 1] == str(checkpoint.resolve())
    assert command[command.index("--directory") + 1] == str((tmp_path / "runs/.sam3").resolve())
    assert env["CUDA_VISIBLE_DEVICES"] == "3" and env[SERVER_ENV] == str((tmp_path / "runs/.sam3").resolve())
    assert started[0]["stopped"]
    assert os.environ[SERVER_ENV] == str(tmp_path / "runs/.sam3")
