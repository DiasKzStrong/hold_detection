"""Export a calibrated 3D scene from a completed run, without rerunning COLMAP or SAM 3."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from hold_detection.reconstruction.colmap import (
    colmap_depth_path, read_colmap_cameras, read_colmap_depth, scale_from_reference,
)
from hold_detection.scene.export import export_wall_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed 3D run, such as runs/api/<job-id>/result.")
    parser.add_argument("--scale-reference", required=True, type=Path,
                        help="Registered image name, two undistorted pixels and measured distance in meters.")
    parser.add_argument("--up-reference", type=Path, help="Registered image name and a real vertical reference.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the paired scene and GLB.")
    args = parser.parse_args()

    run = args.run.resolve()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(run):
        parser.error("Choose a new output directory outside the source run.")
    reconstruction = json.loads((run / "reconstruction/reconstruction.json").read_text())
    reference = json.loads(args.scale_reference.read_text())
    image = reference["image"]
    cameras = read_colmap_cameras(reconstruction["camera_model"])
    if image not in cameras:
        parser.error(f"Scale reference frame {image!r} is not registered in this reconstruction.")
    depth = read_colmap_depth(colmap_depth_path(reconstruction["depth_directory"], image))
    scale = scale_from_reference(depth, cameras[image], reference)
    reconstruction.update(units="meters", scale_m_per_unit=scale, scale_reference=reference)
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent, prefix=".planner-calibration-") as temporary:
        staging = Path(temporary)
        (staging / "inference").symlink_to(run / "inference", target_is_directory=True)
        metadata = staging / "reconstruction.json"
        metadata.write_text(json.dumps(reconstruction, indent=2) + "\n")
        scene = export_wall_scene(staging, "3d", metadata, up_reference_path=args.up_reference)
        if scene["up_axis"] != "y":
            parser.error("Vertical is unresolved. Supply --up-reference using a known vertical in a registered frame.")
        # Store a paired export and leave the original HTTP response and its GLB intact.
        artifact = output / "wall_upright.glb"
        scene["wall"]["glb_path"] = str(artifact)
        scene["wall"]["reconstruction"]["glb_path"] = str(artifact)
        metadata.write_text(json.dumps(scene["wall"]["reconstruction"], indent=2, allow_nan=False) + "\n")
        (staging / "scene.json").write_text(json.dumps(scene, indent=2, allow_nan=False) + "\n")
        output.mkdir()
        for filename in ("scene.json", "wall_upright.glb", "reconstruction.json", "inference"):
            (staging / filename).replace(output / filename)
    print(f"Metric Y-up scene and GLB saved to {output}")


if __name__ == "__main__":
    main()
