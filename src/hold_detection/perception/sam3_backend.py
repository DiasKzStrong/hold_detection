"""Official SAM 3 text-prompted masks, kept separate from grip classification."""

from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from .assets import sha256
from .geometry import Detection, box_iou, nms_indices, tile_windows
from .models import resolve_device

SAM3_REPOSITORY = "facebook/sam3"
SAM3_SOURCE_REVISION = "7f473cfd983d5eb43040ff608f66bff0d7bdcb53"
# A tile's detection is the same object as an earlier one of the same label when this much of the
# smaller of the two masks overlaps the other (a fragment of a hold, or a blob over several holds).
SAME_OBJECT_MASK_OVERLAP = 0.5


def doctor() -> dict:
    import importlib.util
    import torch

    cuda = torch.cuda.is_available()
    return {
        "torch": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "sam3_package_installed": importlib.util.find_spec("sam3") is not None,
        "hf_token_environment_present": bool(os.environ.get("HF_TOKEN")),
        "official_sam3_gpu_runtime_available": cuda,
        "note": "This pinned official SAM 3 implementation allocates CUDA tensors during construction.",
    }


def fetch_checkpoint(destination: Path, revision="main") -> Path:
    # HTTP downloads avoid an unnecessary Xet client and its extra service routes.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    # Do not change HF_HOME: that would hide tokens saved by `hf auth login`.
    os.environ.setdefault("HF_HUB_CACHE", str(Path.cwd() / ".cache" / "huggingface" / "hub"))
    from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_download, hf_hub_url
    from huggingface_hub.errors import HfHubHTTPError

    try:
        metadata = get_hf_file_metadata(
            hf_hub_url(SAM3_REPOSITORY, "sam3.pt", revision=revision), token=get_token(),
        )
        target = Path(hf_hub_download(
            repo_id=SAM3_REPOSITORY, filename="sam3.pt", revision=metadata.commit_hash,
            local_dir=str(destination),
        ))
    except HfHubHTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        raise RuntimeError(
            f"Official SAM 3 checkpoint access failed (HTTP {status}). "
            "Check network access to huggingface.co and cas-bridge.xethub.hf.co, "
            "approved access to facebook/sam3, and HF_TOKEN or hf auth login. "
            "Do not paste tokens into chat."
        ) from None
    except Exception as error:
        # Hub releases use requests, httpx or httpx2. Proxy CONNECT failures can
        # occur before an HTTP response exists; never echo a signed redirect URL.
        if type(error).__module__.split(".")[0] not in {
            "requests", "httpx", "httpx2", "httpcore", "httpcore2",
        }:
            raise
        raise RuntimeError(
            f"Official SAM 3 download failed at the network/proxy layer ({type(error).__name__}). "
            "Allow huggingface.co and cas-bridge.xethub.hf.co in environment settings, "
            "then retry. Approved facebook/sam3 access and Hugging Face authentication "
            "are also required."
        ) from None
    digest = sha256(target)
    expected = metadata.etag.strip('"')
    if re.fullmatch(r"[0-9a-f]{64}", expected) and digest != expected:
        raise ValueError("SAM 3 checksum does not match the official Hub metadata; do not use this file")
    manifest = {
        "repository": SAM3_REPOSITORY, "revision": metadata.commit_hash,
        "filename": "sam3.pt", "sha256": digest, "size_bytes": target.stat().st_size,
        "official_etag": metadata.etag,
    }
    (target.parent / "checkpoint.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return target


def decode_predictions(result, width: int, height: int, iou: float, max_det: int,
                       label="hold"):
    """Convert official N×1×H×W masks, keeping identity through filtering/NMS."""
    # Autocast may return BF16, which NumPy cannot represent directly.
    boxes = result["boxes"].detach().float().cpu().numpy()
    scores = result["scores"].detach().float().cpu().numpy().reshape(-1)
    # Official processor masks are already thresholded; keep them compact/binary.
    masks = result["masks"].detach().bool().cpu().numpy()
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3 or masks.shape[1:] != (height, width):
        raise ValueError("SAM 3 returned masks in unexpected image coordinates")
    if len(boxes) != len(scores) or len(scores) != len(masks):
        raise ValueError("SAM 3 masks, boxes and scores have different counts")
    detections, aligned_masks = [], []
    for box, score, mask in zip(boxes, scores, masks):
        if not np.isfinite(box).all() or not math.isfinite(float(score)):
            continue
        if not 0 <= float(score) <= 1:
            continue
        x1, y1, x2, y2 = map(float, box)
        bbox = (max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2))
        mask = np.asarray(mask, dtype=bool)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1] or not mask.any():
            continue
        detections.append(Detection(bbox, float(score), label, label_is_type=False))
        aligned_masks.append((mask, float(score)))
    kept = nms_indices(detections, iou)
    if len(kept) > max_det:
        kept = sorted(sorted(kept, key=lambda i: detections[i].score, reverse=True)[:max_det],
                      key=lambda i: (detections[i].bbox[1], detections[i].bbox[0]))
    return [detections[i] for i in kept], [aligned_masks[i] for i in kept]


def merge_prompt_predictions(results, iou: float, max_det: int):
    """Deduplicate aligned detections/masks returned by several text prompts."""
    detections = [detection for prompt_detections, _ in results for detection in prompt_detections]
    masks = [mask for _, prompt_masks in results for mask in prompt_masks]
    kept = nms_indices(detections, iou)
    if len(kept) > max_det:
        kept = sorted(kept, key=lambda index: detections[index].score, reverse=True)[:max_det]
    kept = sorted(kept, key=lambda index: (detections[index].bbox[1], detections[index].bbox[0]))
    return [detections[index] for index in kept], [masks[index] for index in kept]


def cut_by_inner_edge(bbox, window, width: int, height: int) -> bool:
    """
    Tell whether a box found in a tile touches one of the tile's inner edges.

    Such an object is only partly inside the tile; the whole image or a neighbouring tile sees it
    whole. Edges that are also the image's own edges do not count.

    Args:
        bbox (tuple[float, float, float, float]): the box in tile pixels.
        window (tuple[int, int, int, int]): the tile's left, top, right and bottom in image pixels.
        width (int): the image width.
        height (int): the image height.

    Returns:
        bool: True when the box is cut by an inner tile edge.
    """
    left, top, right, bottom = window
    x1, y1, x2, y2 = bbox
    return ((left > 0 and x1 <= 1) or (top > 0 and y1 <= 1)
            or (right < width and x2 >= right - left - 1)
            or (bottom < height and y2 >= bottom - top - 1))


def add_tile_detections(detections: list, masks: list, areas: list, window, tile_detections: list,
                        tile_masks: list, width: int, height: int, iou: float, max_det: int) -> int:
    """
    Add the objects one tile found that the detections so far do not already have.

    The lists are extended in place, so detections found earlier keep their order and hold
    numbers. A tile's detection is skipped when an inner tile edge cuts it, when its box overlaps
    an earlier box by more than `iou`, or when its mask and an earlier mask of the same label are
    mostly the same pixels (see SAME_OBJECT_MASK_OVERLAP). A hold on a volume is kept, because the
    labels differ.

    Args:
        detections (list[Detection]): the detections so far, in image pixels.
        masks (list[tuple[np.ndarray, float]]): their full-image masks and scores.
        areas (list[int]): their mask areas in pixels.
        window (tuple[int, int, int, int]): the tile's left, top, right and bottom.
        tile_detections (list[Detection]): the tile's detections, in tile pixels.
        tile_masks (list[tuple[np.ndarray, float]]): their tile-sized masks and scores.
        width (int): the image width.
        height (int): the image height.
        iou (float): the box overlap above which two detections are the same object.
        max_det (int): the most detections to keep in all.

    Returns:
        int: the number of detections added.
    """
    left, top, right, bottom = window
    added = 0
    for detection, (mask, score) in zip(tile_detections, tile_masks):
        if len(detections) >= max_det:
            break
        if cut_by_inner_edge(detection.bbox, window, width, height):
            continue
        x1, y1, x2, y2 = detection.bbox
        bbox = (x1 + left, y1 + top, x2 + left, y2 + top)
        # Compare masks only inside this detection's box, in whole pixels.
        cx1, cy1 = max(0, math.floor(x1)), max(0, math.floor(y1))
        cx2, cy2 = min(right - left, math.ceil(x2)), min(bottom - top, math.ceil(y2))
        own = mask[cy1:cy2, cx1:cx2]
        area = int(mask.sum())
        duplicate = False
        for other, (other_mask, _), other_area in zip(detections, masks, areas):
            box_overlap = box_iou(bbox, other.bbox)
            if box_overlap > iou:
                duplicate = True
            elif other.label == detection.label and box_overlap > 0:
                shared = int((own & other_mask[top + cy1:top + cy2, left + cx1:left + cx2]).sum())
                duplicate = shared > SAME_OBJECT_MASK_OVERLAP * max(1, min(area, other_area))
            if duplicate:
                break
        if duplicate:
            continue
        full = np.zeros((height, width), dtype=bool)
        full[top:bottom, left:right] = mask
        detections.append(Detection(bbox, detection.score, detection.label, label_is_type=False))
        masks.append((full, score))
        areas.append(area)
        added += 1
    return added


class Sam3Detector:
    method = "sam3_text_prompt"
    score_method = "concept_presence_times_instance_score"

    def __init__(self, checkpoint: Path, prompts, device="auto", threads=4):
        import torch

        self.device = resolve_device(device)
        if not self.device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError(
                "Official SAM 3 at the pinned revision requires an NVIDIA CUDA GPU; "
                "this runtime has no usable CUDA device. Run holds sam3-doctor. "
                "YOLO prediction and the results gallery still work on CPU."
            )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing SAM 3 weights: {checkpoint}. Run holds fetch-sam3.")
        manifest = checkpoint.parent / "checkpoint.json"
        if manifest.is_file():
            saved = json.loads(manifest.read_text())
            if saved.get("filename") == checkpoint.name and sha256(checkpoint) != saved["sha256"]:
                raise ValueError("Local SAM 3 checkpoint checksum mismatch")
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        torch.set_num_threads(threads)
        # The builder only recognizes 'cuda', not 'cuda:1'; its cache is also device-local.
        with torch.cuda.device(self.device):
            self.model = build_sam3_image_model(
                device="cuda", checkpoint_path=str(checkpoint), load_from_HF=False,
                enable_inst_interactivity=False, compile=False,
            )
        self.processor = Sam3Processor(self.model, device=self.device)
        self.prompts = prompts if isinstance(prompts, list) else [("hold", prompts)]
        self._detections, self._masks = None, None

    def _detect_window(self, image, iou: float, max_det: int):
        """
        Run every text prompt on one image and merge the prompts' detections.

        Args:
            image (PIL.Image.Image): the whole frame or one tile of it.
            iou (float): the NMS box overlap.
            max_det (int): the most detections to keep.

        Returns:
            tuple[list[Detection], list[tuple[np.ndarray, float]]]: detections in this image's
            pixels and their aligned masks and scores.
        """
        import torch

        context = nullcontext()
        if self.device.startswith("cuda"):
            with torch.cuda.device(self.device):
                # Colab T4 can store/emulate BF16 but lacks native BF16 compute.
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
            context = torch.autocast("cuda", dtype=dtype)
        with torch.inference_mode(), context:
            state = self.processor.set_image(image)
            results = []
            for label, prompt in self.prompts:
                result = self.processor.set_text_prompt(prompt=prompt, state=state)
                results.append(decode_predictions(
                    result, *image.size, iou, max_det, label=label,
                ))
        return merge_prompt_predictions(results, iou, max_det)

    def detect(self, image, confidence=0.5, iou=0.5, max_det=500, tile_size=0, overlap=0.25, **kwargs):
        """
        Find holds and volumes in a frame with SAM 3's text prompts.

        SAM 3 shrinks every image to 1008 px, so in a wide photo small holds can be missed. With a
        tile size, SAM 3 also looks at overlapping tiles of the frame and adds the objects that
        only the tiles found, after the whole frame's detections (see add_tile_detections).

        Args:
            image (PIL.Image.Image): the frame.
            confidence (float): the minimum SAM 3 detection score.
            iou (float): the box overlap above which two detections are the same object.
            max_det (int): the most detections to keep.
            tile_size (int): the tile edge in pixels, or 0 for the whole frame only. A frame no
                larger than one tile is not tiled.
            overlap (float): how much neighbouring tiles overlap, as a fraction of a tile.
            **kwargs: other run_inference settings, such as imgsz, which SAM 3 does not use.

        Returns:
            list[Detection]: the detections; segment() returns their masks.
        """
        self._detections, self._masks = None, None
        self.processor.confidence_threshold = confidence
        detections, masks = self._detect_window(image, iou, max_det)
        width, height = image.size
        if tile_size and (width > tile_size or height > tile_size):
            areas = [int(mask.sum()) for mask, _ in masks]
            for window in tile_windows(width, height, tile_size, overlap):
                tile_detections, tile_masks = self._detect_window(image.crop(window), iou, max_det)
                add_tile_detections(detections, masks, areas, window, tile_detections, tile_masks,
                                    width, height, iou, max_det)
        self._detections, self._masks = detections, masks
        return self._detections

    def segment(self, image, detections):
        if self._detections is None or detections != self._detections:
            raise ValueError("SAM 3 masks must be consumed with their corresponding detection call")
        return self._masks
