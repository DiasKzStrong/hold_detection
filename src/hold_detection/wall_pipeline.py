"""Orchestrate wall analysis stages for a complete 2D or 3D run."""

from pathlib import Path
import signal

from .capture.prepare import DEFAULT_MAX_FRAMES
from .perception.segmentation import PipelinePaused, segment_capture


def analyze_wall(source, output, mode="2d", sam_weights=None, type_weights=None,
                 device="0", max_frames=DEFAULT_MAX_FRAMES, colmap="colmap", scale_m_per_unit=None,
                 quality="medium", annotations=None, confidence=0.5, scale_reference=None,
                 type_imgsz=1024, type_min_score=0.5, bolt_spacing_m=None, diagonal_bolt_spacing_m=None,
                 frontal_photo=None):
    """
    Run the complete photo/video workflow; resume completed preparation and reconstruction.

    Args:
        source (Path | str): a photo, photo folder, ZIP or video to analyze.
        output (Path | str): the run directory to create or resume.
        mode (str): "2d" for one photo, "3d" for a multi-view capture.
        sam_weights (Path | str | None): the SAM 3 checkpoint.
        type_weights (Path | str | None): the optional YOLO hold-type checkpoint.
        device (str): the CUDA device index, or "cpu".
        max_frames (int): the most photos or video frames to keep; larger inputs are sampled evenly.
        colmap (str): the COLMAP executable used in 3D.
        scale_m_per_unit (float | None): a known metres-per-unit factor for the 3D reconstruction.
        quality (str): COLMAP quality: "low", "medium", "high" or "extreme".
        annotations (Path | str | None): optional human corrections keyed by hold ID.
        confidence (float): the minimum SAM 3 detection score.
        scale_reference (Path | str | None): optional known-length reference JSON.
        type_imgsz (int): the YOLO hold-type input size.
        type_min_score (float): the minimum YOLO score for an assigned hold type.
        bolt_spacing_m (float | None): the gym's bolt-hole spacing in metres for grids with
            horizontal rows; in 3D without another scale, the scale is measured from the grid.
        diagonal_bolt_spacing_m (float | None): the spacing for diagonal grids; None uses bolt_spacing_m.
        frontal_photo (str | None): in a 3D photo folder, the frontal photo's path relative to it;
            it is always kept, and the scene names its frame in "frontal_frame_id".

    Returns:
        dict: the exported scene, also written to output/scene.json.
    """
    from .capture import prepare_capture
    from .reconstruction import reconstruct_wall
    from .scene import export_wall_scene
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stop = output / "STOP_REQUESTED"
    if stop.exists():
        stop.unlink()

    def request_pause(signum, frame):
        stop.touch()

    previous = {sig: signal.signal(sig, request_pause) for sig in {signal.SIGTERM, signal.SIGUSR1}}
    try:
        capture = output / "capture"
        prepare_capture(source, capture, mode=mode, max_frames=max_frames, frontal_photo=frontal_photo)
        if stop.exists():
            raise PipelinePaused("Paused after input preparation")
        reconstruction_path = None
        if mode == "3d":
            reconstruct_wall(capture, output / "reconstruction", colmap, quality, scale_m_per_unit, scale_reference)
            reconstruction_path = output / "reconstruction/reconstruction.json"
        segment_capture(capture, output, reconstruction_path, sam_weights, type_weights, device,
                        confidence, stop, type_imgsz=type_imgsz, type_min_score=type_min_score)
        return export_wall_scene(output, mode, reconstruction_path, annotations,
                                 bolt_spacing_m=bolt_spacing_m if mode == "3d" else None,
                                 diagonal_bolt_spacing_m=diagonal_bolt_spacing_m if mode == "3d" else None)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
