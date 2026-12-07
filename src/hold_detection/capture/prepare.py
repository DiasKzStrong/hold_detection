"""Prepare immutable single-photo, multi-photo and video wall captures."""

import hashlib
import json
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageOps

from .gravity import photo_gravity
from .images import collect_images

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
# COLMAP 3.13 switches bundle adjustment to the GPU from 50 registered images, and the CUDA
# COLMAP build used here has a Ceres without CUDA support, so it aborts. 49 views stay below it:
# 48 close-ups plus one frontal photo.
DEFAULT_MAX_FRAMES = 49


def source_identity(source):
    source = Path(source).resolve()
    paths = sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source]
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError(f"Input does not exist or is empty: {source}")
    return hashlib.sha256(json.dumps([
        (str(p.relative_to(source)) if source.is_dir() else p.name, p.stat().st_size, p.stat().st_mtime_ns)
        for p in paths
    ]).encode()).hexdigest()


def prepare_capture(source, output, mode="2d", max_frames=DEFAULT_MAX_FRAMES, video_stride_seconds=0.75,
                    max_image_edge=1600, crop_xyxy=None, frontal_photo=None):
    """
    Copy oriented RGB frames; 3D ordinary inputs never require a prebuilt GLB.

    Photo sets and videos with more frames than max_frames are sampled evenly down to max_frames.
    A frontal photo is never dropped by sampling, and its frame is marked "frontal".

    Args:
        source (Path | str): a photo, photo folder, photo/Polycam ZIP or video.
        output (Path | str): the capture directory to create or resume.
        mode (str): "2d" for one photo, "3d" for a multi-view capture.
        max_frames (int): the most frames to keep; at least 2, and at least 3 in 3D.
        video_stride_seconds (float): the target time between sampled video frames.
        max_image_edge (int): the longest allowed image edge in pixels after resizing.
        crop_xyxy (list[float] | None): optional normalized left, top, right, bottom crop for 2D.
        frontal_photo (str | None): in a 3D photo folder, the path of the frontal photo, relative to
            the folder; the climber picks the route on this photo.

    Returns:
        dict: the capture manifest also written to output/capture.json.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    if mode not in {"2d", "3d"} or max_frames < 2 or video_stride_seconds <= 0 or max_image_edge < 64:
        raise ValueError("Choose mode 2d/3d, max_frames >= 2 and a positive video stride.")
    if mode == "3d" and max_frames < 3:
        raise ValueError("3D reconstruction requires max_frames >= 3.")
    if crop_xyxy is not None:
        crop_xyxy = list(map(float, crop_xyxy))
        if len(crop_xyxy) != 4:
            raise ValueError("Supply four normalized crop coordinates: left top right bottom")
        left, top, right, bottom = crop_xyxy
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("Crop bounds must describe a nonempty rectangle inside the photo")
        if mode != "2d":
            raise ValueError("Cropping is supported for single-photo 2D captures")
    if source.is_dir() and output.is_relative_to(source):
        raise ValueError("Output must be outside the input directory.")
    frontal = None
    if frontal_photo is not None:
        frontal = (source / frontal_photo).resolve() if source.is_dir() else None
        if mode != "3d" or frontal is None or not frontal.is_relative_to(source) or not frontal.is_file():
            raise ValueError("A frontal photo must be a file inside a 3D photo folder")
    signature = {"source": str(source), "identity": source_identity(source), "mode": mode,
                 "max_frames": max_frames, "video_stride_seconds": video_stride_seconds,
                 "max_image_edge": max_image_edge}
    if crop_xyxy is not None:
        signature["crop_xyxy_normalized"] = crop_xyxy
    if frontal is not None:
        signature["frontal_photo"] = frontal.relative_to(source).as_posix()
    marker = output / "capture.json"
    if marker.exists():
        manifest = json.loads(marker.read_text())
        if manifest["settings"] != signature:
            raise ValueError("Capture settings/input changed; choose a new output.")
        if not all((output / item["path"]).is_file() for item in manifest["frames"]):
            raise ValueError("Prepared capture is incomplete; choose a new output.")
        return manifest
    settings_file = output / "capture_settings.json"
    if output.exists():
        if not settings_file.is_file() or json.loads(settings_file.read_text()) != signature:
            raise FileExistsError("Incomplete capture output has different/unknown settings; choose a new output")
    output.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(signature, indent=2) + "\n")
    images = output / "images"
    images.mkdir(exist_ok=True)
    frames = []

    def save(image, origin, timestamp=None):
        """
        Orient, crop and resize one frame, and record it in the manifest.

        Args:
            image (PIL.Image.Image): the source photo or video frame.
            origin (Path): the file it came from.
            timestamp (float | None): the video time in seconds, or None for photos.

        Returns:
            None
        """
        path = images / f"frame_{len(frames):05d}.jpg"
        oriented = ImageOps.exif_transpose(image).convert("RGB")
        # The phone's gravity reading, in the camera axes of the upright frame; cropping and
        # resizing don't change directions. None for videos and photos without a reading.
        frame = {"path": path.relative_to(output).as_posix(), "source": str(origin),
                 "timestamp_seconds": timestamp, "gravity_camera": photo_gravity(image, oriented.size)}
        if crop_xyxy is not None:
            width, height = oriented.size
            box = (floor(left * width), floor(top * height), ceil(right * width), ceil(bottom * height))
            frame["input_crop"] = {"coordinate_frame": "exif_oriented_source_pixels",
                                   "source_size_wh": [width, height], "crop_xyxy_px": list(box)}
            oriented = oriented.crop(box)
        oriented.thumbnail((max_image_edge, max_image_edge), Image.Resampling.LANCZOS)
        oriented.save(path, quality=97)
        if frontal is not None and Path(origin).resolve() == frontal:
            frame["frontal"] = True
        frames.append(frame)

    if source.suffix.lower() in VIDEO_EXTENSIONS:
        if mode != "3d":
            raise ValueError("2D mode accepts one photograph; use 3D mode for video.")
        import cv2
        video = cv2.VideoCapture(str(source))
        try:
            fps, count = video.get(cv2.CAP_PROP_FPS), video.get(cv2.CAP_PROP_FRAME_COUNT)
            if not video.isOpened() or fps <= 0 or count <= 0:
                raise ValueError("Cannot read the video frame rate/count.")
            import numpy as np
            sample_count = min(int(count), max_frames, max(3, int(count / fps / video_stride_seconds)))
            indices = np.linspace(0, int(count) - 1, sample_count, dtype=int)
            for index in indices:
                video.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, frame = video.read()
                if ok:
                    save(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), source, round(index / fps, 4))
        finally:
            video.release()
        kind = "video"
    else:
        if source.suffix.lower() == ".zip":
            from .inputs import prepare_inputs
            prepared = prepare_inputs([source], output / "extracted")
            paths = collect_images(prepared.source)
        else:
            paths = collect_images(source)
        if mode == "2d" and len(paths) != 1:
            raise ValueError("2D mode requires exactly one photo.")
        if frontal is not None and frontal not in [path.resolve() for path in paths]:
            raise ValueError("The frontal photo is not a supported image")
        if len(paths) > max_frames:
            import numpy as np
            others = [path for path in paths if path.resolve() != frontal]
            keep = max_frames - (frontal is not None)
            kept = {others[i] for i in np.linspace(0, len(others) - 1, keep, dtype=int)}
            paths = [path for path in paths if path in kept or path.resolve() == frontal]
        for path in paths:
            with Image.open(path) as image:
                save(image, path)
        kind = "photos"
    if mode == "3d" and len(frames) < 3:
        raise ValueError("3D reconstruction requires at least three overlapping views; more views are recommended.")
    manifest = {"schema_version": "1.0", "settings": signature, "input_kind": kind,
                "image_source": str(images), "frames": frames}
    marker.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
