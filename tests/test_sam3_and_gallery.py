import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from hold_detection.perception.assets import sha256
from hold_detection.cli import main, parser
from hold_detection.review.gallery import asset_url, build_gallery
from hold_detection.perception.geometry import Detection, tile_windows
from hold_detection.perception.inference import make_hold_record, run_inference
from hold_detection.perception.sam3_backend import (Sam3Detector, add_tile_detections, decode_predictions,
                                                    fetch_checkpoint)


def predictions():
    masks = torch.zeros((4, 1, 20, 30), dtype=torch.bool)
    masks[0, 0, 8:18, 10:20] = True
    masks[1, 0, 1:5, 1:5] = True
    masks[2, 0, 8:18, 11:21] = True
    # The fourth is an empty mask and must not become a hold.
    return {"boxes": torch.tensor([[10, 8, 20, 18], [1, 1, 5, 5], [11, 8, 21, 18], [1, 8, 8, 15]]),
            "scores": torch.tensor([0.8, 0.9, 0.7, 0.95]), "masks": masks}


def test_sam3_nms_preserves_correct_masks_and_does_not_invent_types():
    detections, masks = decode_predictions(predictions(), 30, 20, 0.5, 500)
    assert len(detections) == 2
    assert detections[0].bbox == (1, 1, 5, 5)
    assert masks[0][0].sum() == 16
    assert masks[1][0].sum() == 100
    record = make_hold_record(detections[0], 1, None, 0.5, masks[0], "sam3_text_prompt")
    assert record["object_kind"] == "hold" and record["grip_type"] == "unknown"
    assert record["type_score"] is None
    assert record["review_reasons"] == ["type_not_inferred"]
    classified = make_hold_record(detections[0], 1, {"jug": 0.9, "crimp": 0.1}, 0.5)
    assert classified["grip_type"] == "jug" and not classified["needs_review"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("floating_masks", [False, True])
def test_sam3_mixed_precision_outputs_convert_to_numpy_without_losing_alignment(dtype, floating_masks):
    result = predictions()
    result["boxes"] = result["boxes"].to(dtype).requires_grad_()
    result["scores"] = result["scores"].to(dtype).requires_grad_()
    if floating_masks:
        result["masks"] = result["masks"].to(dtype).requires_grad_()
    detections, masks = decode_predictions(result, 30, 20, 0.5, 500)
    assert [d.bbox for d in detections] == [(1, 1, 5, 5), (10, 8, 20, 18)]
    assert detections[0].score == float(result["scores"][1].detach().float())
    assert detections[1].score == float(result["scores"][0].detach().float())
    assert [mask.dtype for mask, _ in masks] == [np.dtype(bool), np.dtype(bool)]
    assert [int(mask.sum()) for mask, _ in masks] == [16, 100]
    assert [score for _, score in masks] == [d.score for d in detections]
    assert result["boxes"].dtype == dtype  # Conversion must not mutate model outputs.


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sam3_adapter_consumes_official_processor_outputs_and_rejects_stale_masks(tmp_path, dtype):
    prompts_seen = []

    class Processor:
        def set_image(self, image):
            assert image.size == (30, 20)
            return {"image_set": True}

        def set_text_prompt(self, prompt, state):
            assert state["image_set"]
            prompts_seen.append(prompt)
            return {name: tensor.to(dtype) for name, tensor in predictions().items()}

    detector = Sam3Detector.__new__(Sam3Detector)
    detector.device = "cpu"
    detector.prompts = [("hold", "climbing hold"), ("hold", "climbing foothold")]
    detector.processor = Processor()
    detector._detections, detector._masks = None, None
    with pytest.raises(ValueError, match="corresponding"):
        detector.segment(None, [])
    source = tmp_path / "wall.jpg"
    Image.new("RGB", (30, 20), (60, 90, 120)).save(source)
    output = tmp_path / "run"
    summary = run_inference(source, output, detector, segmenter=detector)
    assert summary["segmentation_enabled"] and summary["detection_count"] == 2
    assert prompts_seen == ["climbing hold", "climbing foothold"]
    frame_path = next(output.glob("*/holds.json"))
    frame = json.loads(frame_path.read_text())
    assert frame["holds"][0]["segmentation_method"] == "sam3_text_prompt"
    assert frame["holds"][0]["segmentation_score_method"] == "concept_presence_times_instance_score"
    assert all(h["type_score"] is None for h in frame["holds"])
    html = (output / "index.html").read_text()
    assert "mask PNG" in html and "detection score" in html
    assert "type not inferred" not in html
    assert "scene.json" in html and "Route review" in html
    assert "route_candidate_0001" in html


def box_mask(height, width, box):
    """
    A mask with one filled rectangle.

    Args:
        height (int): mask height.
        width (int): mask width.
        box (tuple[int, int, int, int]): left, top, right and bottom of the rectangle.

    Returns:
        np.ndarray: the boolean mask.
    """
    mask = np.zeros((height, width), dtype=bool)
    mask[box[1]:box[3], box[0]:box[2]] = True
    return mask


def test_tiles_add_only_objects_the_whole_frame_missed():
    width, height = 40, 30
    hold = Detection((2, 2, 14, 12), 0.9, "hold", label_is_type=False)
    volume = Detection((16, 2, 36, 12), 0.8, "volume", label_is_type=False)
    detections = [hold, volume]
    masks = [(box_mask(height, width, (2, 2, 14, 12)), 0.9), (box_mask(height, width, (16, 2, 36, 12)), 0.8)]
    areas = [int(mask.sum()) for mask, _ in masks]

    def tile(window, boxes):
        """Tile detections and masks for boxes given in tile pixels, as (box, label) pairs."""
        w, h = window[2] - window[0], window[3] - window[1]
        found = [Detection(tuple(map(float, box)), 0.7, label, label_is_type=False) for box, label in boxes]
        return found, [(box_mask(h, w, box), 0.7) for box, _ in boxes]

    first = (0, 0, 30, 20)
    found, found_masks = tile(first, [
        ((2, 2, 14, 13), "hold"),    # the whole frame's hold again: same box
        ((4, 4, 8, 8), "hold"),      # a piece of that hold: its mask lies inside the hold's mask
        ((20, 4, 24, 8), "hold"),    # a small hold on the volume: new, kept
        ((25, 15, 30, 18), "hold"),  # cut by the tile's inner right edge
    ])
    assert add_tile_detections(detections, masks, areas, first, found, found_masks, width, height, 0.5, 500) == 1
    second = (20, 10, 40, 30)
    found, found_masks = tile(second, [((10, 10, 14, 14), "hold")])  # a small hold only tiles see
    assert add_tile_detections(detections, masks, areas, second, found, found_masks, width, height, 0.5, 500) == 1
    third = (16, 8, 40, 30)
    found, found_masks = tile(third, [((14, 12, 18, 16), "hold")])  # the same small hold, seen again
    assert add_tile_detections(detections, masks, areas, third, found, found_masks, width, height, 0.5, 500) == 0

    # The whole frame's detections keep their places, so their hold numbers do not change.
    assert detections[:2] == [hold, volume]
    assert [d.bbox for d in detections[2:]] == [(20.0, 4.0, 24.0, 8.0), (30.0, 20.0, 34.0, 24.0)]
    assert all(mask.shape == (height, width) for mask, _ in masks)
    assert masks[3][0][20:24, 30:34].all() and masks[3][0].sum() == 16
    assert areas == [int(mask.sum()) for mask, _ in masks]
    # No more than max_det detections in all.
    found, found_masks = tile(second, [((2, 2, 6, 6), "hold")])
    assert add_tile_detections(detections, masks, areas, second, found, found_masks, width, height, 0.5, 4) == 0


def test_sam3_tiles_the_frame_only_when_asked():
    windows_seen = []

    class Processor:
        def set_image(self, image):
            windows_seen.append(image.size)
            return {"size": image.size}

        def set_text_prompt(self, prompt, state):
            w, h = state["size"]
            box = (30, 20, 38, 28) if (w, h) == (40, 30) else (5, 5, 9, 9)
            mask = torch.from_numpy(box_mask(h, w, box))[None, None]
            return {"boxes": torch.tensor([box], dtype=torch.float32), "scores": torch.tensor([0.9]), "masks": mask}

    detector = Sam3Detector.__new__(Sam3Detector)
    detector.device = "cpu"
    detector.prompts = [("hold", "climbing hold")]
    detector.processor = Processor()
    image = Image.new("RGB", (40, 30))

    assert [d.bbox for d in detector.detect(image)] == [(30, 20, 38, 28)]
    assert windows_seen == [(40, 30)]

    windows_seen.clear()
    detections = detector.detect(image, confidence=0.4, tile_size=20, overlap=0.25)
    windows = tile_windows(40, 30, 20, 0.25)
    assert windows_seen == [(40, 30)] + [(20, 20)] * len(windows)
    assert detector.processor.confidence_threshold == 0.4
    # The whole frame's hold first, then each tile's small hold at its place in the frame.
    assert detections[0].bbox == (30, 20, 38, 28)
    assert {d.bbox for d in detections[1:]} == {(left + 5.0, top + 5.0, left + 9.0, top + 9.0)
                                                 for left, top, _, _ in windows}
    masks = detector.segment(image, detections)
    assert len(masks) == len(detections) and all(mask.shape == (30, 40) for mask, _ in masks)
    left, top = windows[-1][:2]
    assert masks[-1][0][top + 5:top + 9, left + 5:left + 9].all() and masks[-1][0].sum() == 16


def test_sam3_checkpoint_download_pins_resolved_commit_and_checks_official_hash(tmp_path, monkeypatch):
    weight = tmp_path / "sam3.pt"
    weight.write_bytes(b"test checkpoint bytes")
    calls = []

    class HubError(Exception):
        pass

    def download(**kwargs):
        calls.append(kwargs)
        return str(weight)

    metadata = SimpleNamespace(commit_hash="a" * 40, etag=sha256(weight))
    fake_hub = SimpleNamespace(
        get_hf_file_metadata=lambda *a, **k: metadata,
        get_token=lambda: None,
        hf_hub_download=download,
        hf_hub_url=lambda *a, **k: "https://huggingface.co/facebook/sam3/resolve/main/sam3.pt",
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", SimpleNamespace(HfHubHTTPError=HubError))
    assert fetch_checkpoint(tmp_path) == weight
    assert calls[0]["revision"] == "a" * 40
    assert json.loads((tmp_path / "checkpoint.json").read_text())["sha256"] == sha256(weight)
    metadata.etag = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        fetch_checkpoint(tmp_path)


def test_sam3_fails_clearly_without_cuda_before_creating_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    image = tmp_path / "wall.jpg"
    Image.new("RGB", (30, 20)).save(image)
    assert main(["sam3", str(image), "--output", str(tmp_path / "run")]) == 1
    assert "requires an NVIDIA CUDA GPU" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
    args = parser().parse_args(["sam3", str(image), "--output", "run"])
    assert args.prompt is None and args.volume_prompt is None and args.classifier == "none"


def test_gallery_escapes_labels_and_rejects_external_assets_and_user_files(tmp_path):
    run = tmp_path / "run"
    frame = run / "frame"
    frame.mkdir(parents=True)
    record = make_hold_record(Detection((0, 0, 5, 5), 0.8, "jug"), 1, None, 0.5)
    record["crop_path"] = "crop.jpg"
    (run / "summary.json").write_text(json.dumps({"frame_count": 1, "detection_count": 1,
                                                "segmentation_enabled": False}))
    (frame / "holds.json").write_text(json.dumps({"source_image": '<script>alert(1)</script>.jpg', "holds": [record]}))
    path = build_gallery(run)
    html = path.read_text()
    assert "<script>alert(1)</script>" not in html
    assert "script&gt;.jpg" in html
    assert build_gallery(run) == path
    with pytest.raises(ValueError, match="escapes"):
        asset_url(run, frame, "../../private.jpg")
    path.write_text("user-written page")
    with pytest.raises(FileExistsError):
        build_gallery(run)
