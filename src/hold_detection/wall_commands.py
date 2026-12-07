"""Argument parsing for training and complete wall-analysis stages."""

import json
from pathlib import Path

from .capture.prepare import DEFAULT_MAX_FRAMES


def add_wall_commands(commands):
    """
    Register the training and complete wall-analysis subcommands on the CLI.

    Args:
        commands (argparse._SubParsersAction): the subparser collection of the main parser.

    Returns:
        None
    """
    download = commands.add_parser("download-yolo", help="Download HoldClassificatore from Roboflow using an environment key")
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--version", type=int, required=True)
    download.add_argument("--project", choices=["holdclassificatore_v3_mix", "holdclassificatore_v2.2"], default="holdclassificatore_v3_mix")
    match = commands.add_parser("match-annotated-glb", help="Match reconstructed holds to annotated GLB object IDs")
    match.add_argument("scene_path", type=Path)
    match.add_argument("--annotated-glb", type=Path, required=True)
    match.add_argument("--transform", type=Path, required=True)
    match.add_argument("--output", type=Path, required=True)
    match.add_argument("--maximum-distance-m", type=float, default=0.1)
    prepare = commands.add_parser("prepare-yolo", help="Validate a HoldClassificatore YOLO detection export")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("train-yolo", help="Fine-tune the six-class YOLO26 detector")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--model", default="yolo26m.pt")
    for name, default in [("epochs", 100), ("imgsz", 1024), ("batch", 8), ("workers", 2)]:
        train.add_argument(f"--{name}", type=int, default=default)
    train.add_argument("--device", default="0")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--stop-file", type=Path)
    evaluate = commands.add_parser("evaluate-yolo", help="Evaluate validation-selected YOLO weights")
    evaluate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--split", choices=["val", "test"], default="val")
    evaluate.add_argument("--device", default="0")
    evaluate.add_argument("--imgsz", type=int, default=1024)

    capture = commands.add_parser("prepare-capture", help="Prepare a single photo, multiple photos or a video")
    capture.add_argument("source", type=Path)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--mode", choices=["2d", "3d"], required=True)
    capture.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    capture.add_argument("--video-stride-seconds", type=float, default=0.75)
    capture.add_argument("--max-image-edge", type=int, default=1600)
    capture.add_argument("--frontal-photo", help="3D photo folder only: the frontal photo, relative to the folder; never dropped")
    capture.add_argument("--crop-xyxy", type=float, nargs=4,
                         metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                         help="2D crop bounds normalized to the EXIF-oriented source photo")
    reconstruct = commands.add_parser("reconstruct-wall", help="Reconstruct an ordinary RGB capture with CUDA COLMAP")
    reconstruct.add_argument("capture", type=Path)
    reconstruct.add_argument("--output", type=Path, required=True)
    reconstruct.add_argument("--colmap", default="colmap")
    reconstruct.add_argument("--quality", choices=["low", "medium", "high", "extreme"], default="medium")
    reconstruct.add_argument("--scale-m-per-unit", type=float)
    reconstruct.add_argument("--scale-reference", type=Path)
    segment = commands.add_parser("segment-capture", help="Resume per-frame SAM3 segmentation and YOLO type proposals")
    segment.add_argument("capture", type=Path)
    segment.add_argument("--run", type=Path, required=True)
    segment.add_argument("--reconstruction-path", type=Path)
    segment.add_argument("--sam-weights", type=Path, required=True)
    segment.add_argument("--type-weights", type=Path)
    segment.add_argument("--type-imgsz", type=int, default=1024, help="YOLO hold-type inference input size")
    segment.add_argument("--type-min-score", type=float, default=0.5, help="Minimum YOLO score for an assigned hold type")
    segment.add_argument("--device", default="0")
    segment.add_argument("--confidence", type=float, default=0.5)
    segment.add_argument("--stop-file", type=Path)
    export = commands.add_parser("export-wall", help="Fuse observations and export the common scene.json contract")
    export.add_argument("run", type=Path)
    export.add_argument("--mode", choices=["2d", "3d"], required=True)
    export.add_argument("--reconstruction-path", type=Path)
    export.add_argument("--annotations-path", type=Path)
    export.add_argument("--up-reference", dest="up_reference_path", type=Path,
                        help="JSON with the image name and bottom_px/top_px on a real vertical line")
    export.add_argument("--bolt-spacing-m", type=float,
                        help="Distance between neighbouring bolt holes of a grid with horizontal rows; "
                        "scales an unscaled 3D reconstruction")
    export.add_argument("--diagonal-bolt-spacing-m", type=float,
                        help="The same for a diagonal grid; defaults to --bolt-spacing-m")
    analyze = commands.add_parser("analyze-wall", help="Complete 2D photo or 3D photos/video wall analysis")
    analyze.add_argument("source", type=Path)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--mode", choices=["2d", "3d"], required=True)
    analyze.add_argument("--sam-weights", type=Path, required=True)
    analyze.add_argument("--type-weights", type=Path)
    analyze.add_argument("--type-imgsz", type=int, default=1024, help="YOLO hold-type inference input size")
    analyze.add_argument("--type-min-score", type=float, default=0.5, help="Minimum YOLO score for an assigned hold type")
    analyze.add_argument("--device", default="0")
    analyze.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    analyze.add_argument("--colmap", default="colmap")
    analyze.add_argument("--scale-m-per-unit", type=float)
    analyze.add_argument("--scale-reference", type=Path)
    analyze.add_argument("--quality", choices=["low", "medium", "high", "extreme"], default="medium")
    analyze.add_argument("--annotations", type=Path)
    analyze.add_argument("--confidence", type=float, default=0.5)
    analyze.add_argument("--bolt-spacing-m", type=float,
                         help="Distance between neighbouring bolt holes of a grid with horizontal rows; "
                         "scales an unscaled 3D reconstruction")
    analyze.add_argument("--diagonal-bolt-spacing-m", type=float,
                         help="The same for a diagonal grid; defaults to --bolt-spacing-m")
    analyze.add_argument("--frontal-photo", help="3D photo folder only: the frontal photo, relative to the folder; never dropped")
    picker = commands.add_parser("route-picker", help="Write an HTML page to pick a route's holds on a scene's photo")
    picker.add_argument("scene", type=Path, help="scene.json or its analysis folder")
    picker.add_argument("--output", type=Path, required=True, help="The HTML page to write")
    picker.add_argument("--frame", help="3D only: the frame to pick on, such as frame_00046; default: the frontal frame")
    picker.add_argument("--image", type=Path, help="The photo, when the scene's recorded path is not on this computer")
    route = commands.add_parser("planner-input", help="Write the planner's route scene for holds picked on the scene's photo")
    route.add_argument("scene", type=Path, help="scene.json or its analysis folder")
    route.add_argument("selection", type=Path, help="selection.json from route-picker")
    route.add_argument("--output", type=Path, required=True)
    frontal = commands.add_parser("frontal-planner-input",
                                  help="Write the planner's route scene for holds picked on a frontal photo's 2D analysis")
    frontal.add_argument("frontal_scene", type=Path, help="The frontal photo's 2D scene.json or analysis folder")
    frontal.add_argument("scene", type=Path, help="The 3D scene.json or analysis folder that includes the frontal photo")
    frontal.add_argument("selection", type=Path, help="selection.json from route-picker on the 2D scene")
    frontal.add_argument("--output", type=Path, required=True)
    frontal.add_argument("--frame", help="The frontal photo's frame in the 3D scene; default: the scene's frontal frame")


def dispatch_wall_command(args):
    implementations = {
        "download-yolo": ("training.yolo26", "download_roboflow_dataset"),
        "match-annotated-glb": ("scene.correspondence", "match_annotated_glb"),
        "prepare-yolo": ("training.yolo26", "prepare_yolo_dataset"),
        "train-yolo": ("training.yolo26", "train_yolo26"),
        "evaluate-yolo": ("training.yolo26", "evaluate_yolo26"),
        "prepare-capture": ("capture", "prepare_capture"),
        "reconstruct-wall": ("reconstruction", "reconstruct_wall"),
        "segment-capture": ("perception.segmentation", "segment_capture"),
        "export-wall": ("scene", "export_wall_scene"),
        "analyze-wall": ("wall_pipeline", "analyze_wall"),
        "route-picker": ("scene.route_tools", "write_route_picker"),
        "planner-input": ("scene.route_tools", "write_planner_input"),
        "frontal-planner-input": ("scene.route_tools", "write_frontal_planner_input"),
    }
    if args.command not in implementations:
        return None
    from importlib import import_module
    from .perception.segmentation import PipelinePaused
    from .training.yolo26 import TrainingPaused
    module, name = implementations[args.command]
    parameters = vars(args).copy()
    parameters.pop("command")
    try:
        result = getattr(import_module(f"hold_detection.{module}"), name)(**parameters)
    except (TrainingPaused, PipelinePaused) as error:
        print(error, flush=True)
        return 75
    print(json.dumps(result, indent=2))
    return 0
