"""Public wall-analysis stages with real images, depth and mesh files."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import trimesh

from hold_detection.capture.prepare import prepare_capture
from hold_detection.perception.geometry import Detection
from hold_detection.perception.inference import run_inference
from hold_detection.reconstruction.colmap import colmap_depth_path, lift_mask, read_colmap_depth, read_colmap_cameras, reconstruct_wall, scale_from_reference
from hold_detection.perception.hold_types import assign_type_proposals
from hold_detection.scene.export import build_wall_scene, export_wall_scene

ROOT = Path(__file__).resolve().parents[1]


def test_every_slurm_entrypoint_has_valid_shell_syntax():
    for path in (ROOT / "scripts/slurm").iterdir():
        if path.suffix in {".sbatch", ".sh"}:
            subprocess.run(["bash", "-n", str(path)], check=True)


def observation(identity="one", frame="a", geometry=None):
    return {"id": identity, "frame_id": frame, "object_kind": "hold",
            "position_2d_normalized": [0.5, 0.5], "size_2d_normalized": [0.1, 0.1],
            "color_rgb": [10, 20, 180],
            "hold_type": "jug", "hold_type_confidence": 0.9,
            "hold_type_source": "yolo26_rgb_joint_score", "geometry": geometry}


def camera():
    return {"width": 8, "height": 8, "fx": 4, "fy": 4, "cx": 4, "cy": 4,
            "rotation": np.eye(3).tolist(), "translation": [0, 0, 0]}


def test_photo_capture_is_oriented_bounded_and_reusable(tmp_path):
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (300, 100), "red").save(photo)
    result = prepare_capture(photo, tmp_path / "capture", max_image_edge=100)
    assert result["settings"]["mode"] == "2d"
    assert Image.open(result["image_source"] + "/frame_00000.jpg").size == (100, 33)
    assert prepare_capture(photo, tmp_path / "capture", max_image_edge=100) == result
    with pytest.raises(ValueError, match="changed"):
        prepare_capture(photo, tmp_path / "capture", max_image_edge=120)


def test_prepare_capture_cli_accepts_an_oriented_heic_photo(tmp_path, capsys):
    from pillow_heif import from_pillow
    from hold_detection.cli import main

    source = tmp_path / "wall.HEIC"
    # HEIC can store portrait-oriented pixels with a legacy EXIF orientation tag.
    image = Image.new("RGB", (80, 120), "blue")
    image.getexif()[274] = 6
    from_pillow(image).save(source, exif=image.getexif().tobytes())

    output = tmp_path / "capture"
    status = main(["prepare-capture", str(source), "--mode", "2d",
                   "--output", str(output), "--max-image-edge", "100"])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    manifest = json.loads(captured.out)
    with Image.open(output / manifest["frames"][0]["path"]) as prepared:
        assert prepared.format == "JPEG"
        assert prepared.size == (67, 100)


def test_photo_crop_uses_oriented_source_pixels_before_resizing(tmp_path):
    source = tmp_path / "photo.jpg"
    photo = Image.new("RGB", (160, 100), "blue")
    photo.getexif()[274] = 6
    photo.save(source, exif=photo.getexif().tobytes())
    output = tmp_path / "capture"
    bounds = [0.2, 0.25, 0.8, 0.75]
    manifest = prepare_capture(source, output, max_image_edge=64, crop_xyxy=bounds)
    frame = manifest["frames"][0]
    assert frame["input_crop"] == {"coordinate_frame": "exif_oriented_source_pixels",
                                  "source_size_wh": [100, 160], "crop_xyxy_px": [20, 40, 80, 120]}
    with Image.open(output / frame["path"]) as prepared:
        assert prepared.size == (48, 64)
    assert prepare_capture(source, output, max_image_edge=64, crop_xyxy=bounds) == manifest
    with pytest.raises(ValueError, match="settings/input changed"):
        prepare_capture(source, output, max_image_edge=64, crop_xyxy=[0.3, 0.25, 0.8, 0.75])
    with pytest.raises(ValueError, match="nonempty rectangle"):
        prepare_capture(source, tmp_path / "invalid", crop_xyxy=[0.8, 0.25, 0.2, 0.75])
    with pytest.raises(ValueError, match="single-photo 2D"):
        prepare_capture(source, tmp_path / "3d", mode="3d", crop_xyxy=bounds)


@pytest.mark.parametrize("frame_count,expected_frames", [(20, 5), (10, 3)])
def test_video_capture_extracts_multiple_views_without_a_glb(tmp_path, frame_count, expected_frames):
    import cv2
    video = tmp_path / "wall.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 24))
    for index in range(frame_count):
        writer.write(np.full((24, 32, 3), index * 10, dtype=np.uint8))
    writer.release()
    result = prepare_capture(video, tmp_path / "capture", mode="3d", max_frames=5)
    assert result["input_kind"] == "video"
    assert len(result["frames"]) == expected_frames
    assert result["frames"][-1]["timestamp_seconds"] == (frame_count - 1) / 5


def test_colmap_depth_format_and_world_projection_have_known_coordinates(tmp_path):
    path = tmp_path / "depth.bin"
    path.write_bytes(b"3&2&1&" + np.array([1, 2, 3, 4, 5, 6], dtype="<f4").tobytes())
    np.testing.assert_array_equal(read_colmap_depth(path), [[1, 2, 3], [4, 5, 6]])
    mask = np.zeros((8, 8), bool)
    mask[3:5, 3:5] = True
    pose = camera()
    pose["translation"] = [1, 0, 0]
    result = lift_mask(np.full((8, 8), 2.0), mask, pose)
    np.testing.assert_allclose(result["position"], [-1, 0, 2], atol=1e-8)
    assert result["protrusion"] == 0
    assert result["wall_normal"][2] == -1


def test_colmap_pose_reader_preserves_blank_track_lines_and_names(tmp_path):
    (tmp_path / "cameras.txt").write_text("1 PINHOLE 8 8 4 4 4 4\n")
    (tmp_path / "images.txt").write_text("1 1 0 0 0 1 2 3 1 first.jpg\n\n2 1 0 0 0 0 0 0 1 second.jpg\n\n")
    cameras = read_colmap_cameras(tmp_path)
    assert set(cameras) == {"first.jpg", "second.jpg"}
    assert cameras["first.jpg"]["translation"] == [1, 2, 3]


def test_sam_instances_receive_at_most_one_valid_type_proposal():
    holds = [{"bbox_xyxy": [0, 0, 10, 10]}, {"bbox_xyxy": [8, 0, 18, 10]}]
    result = assign_type_proposals(holds, [{"bbox_xyxy": [0, 0, 10, 10], "score": 0.9, "label": "jug"}])
    assert [hold["hold_type"] for hold in result] == ["jug", "unknown"]
    assert len(result) == 2


def test_below_threshold_overlaps_do_not_displace_a_valid_type_match():
    holds = [{"bbox_xyxy": [4, 0, 14, 10]}, {"bbox_xyxy": [0, 0, 2, 10]}]
    proposals = [{"bbox_xyxy": [0, 0, 9, 10], "score": 0.9, "label": "jug"},
                 {"bbox_xyxy": [2, 0, 7, 10], "score": 0.9, "label": "crimp"}]
    result = assign_type_proposals(holds, proposals)
    assert [hold["hold_type"] for hold in result] == ["jug", "unknown"]


def test_two_modes_share_schema_and_uncalibrated_3d_never_claims_meters():
    geometry = {"samples": [[0, 0, 2], [0.1, 0, 2], [0, 0.1, 2]],
                "extent": [0.1, 0.1, 0], "wall_normal": [0, 0, -1], "protrusion": 0.02}
    first = observation(geometry=geometry)
    second = observation("two", "b", geometry)
    unmapped = observation("three", "c")
    two_d = build_wall_scene([first], "2d")
    three_d = build_wall_scene([first, second, unmapped], "3d", {"units": "arbitrary"})
    assert set(two_d) == set(three_d)
    assert set(two_d["holds"][0]) == set(three_d["holds"][0])
    assert len(three_d["holds"]) == 2  # Same Physical Hold in two views, plus retained unmapped hold.
    assert three_d["holds"][0]["observation_count"] == 2
    assert three_d["holds"][0]["position_3d_m"] is None
    assert three_d["holds"][0]["volume_m3"] is None
    assert three_d["holds"][1]["position"] is None
    assert "unmapped_3d" in three_d["holds"][1]["flags"]
    assert three_d["review"]["unmapped_hold_count"] == 1
    # Even if an RGB-D fixture is supplied, 2D export must not leak 3D measurements.
    assert two_d["holds"][0]["position_3d"] is None


def test_2d_and_3d_hold_ids_differ_for_the_same_observation_id():
    geometry = {"samples": [[0, 0, 2], [0.1, 0, 2], [0, 0.1, 2]],
                "extent": [0.1, 0.1, 0], "wall_normal": [0, 0, -1], "protrusion": 0.02}
    first = observation(geometry=geometry)
    two_d = build_wall_scene([first], "2d")
    three_d = build_wall_scene([first], "3d", {"units": "arbitrary"})
    assert two_d["holds"][0]["id"] != three_d["holds"][0]["id"]
    # 3D IDs are unchanged: the hash of the first observation's ID alone.
    expected = "hold_" + hashlib.sha256(first["id"].encode()).hexdigest()[:12]
    assert three_d["holds"][0]["id"] == expected
    assert build_wall_scene([first], "2d")["holds"][0]["id"] == two_d["holds"][0]["id"]


def test_single_view_holds_and_human_type_corrections_are_not_discarded():
    scene = build_wall_scene([observation()], "2d")
    identity = scene["holds"][0]["id"]
    corrected = build_wall_scene([observation()], "2d", annotations={
        identity: {"hold_type": "undercling", "is_start": True, "is_top": True},
    })
    assert corrected["holds"][0]["hold_type"] == "undercling"
    assert corrected["holds"][0]["hold_type_source"] == "human"
    assert corrected["holds"][0]["is_start"] is True
    assert corrected["holds"][0]["is_top"] is True
    assert corrected["holds"][0]["is_finish"] is True
    assert corrected["start_hold_ids"] == [identity]
    assert corrected["top_hold_id"] == identity


def test_known_reference_recovers_scale_without_inventing_missing_depth():
    depth = np.full((8, 8), 2.0)
    reference = {"point_a_px": [2, 4], "point_b_px": [6, 4], "distance_m": 1.0}
    assert scale_from_reference(depth, camera(), reference) == 0.5
    depth[4, 2] = 0
    with pytest.raises(ValueError, match="valid stereo depth"):
        scale_from_reference(depth, camera(), reference)


def test_colmap_prefers_geometric_depth_when_both_maps_exist(tmp_path):
    photo = tmp_path / "frame.jpg.photometric.bin"
    photo.touch()
    assert colmap_depth_path(tmp_path, "frame.jpg") == photo
    geometric = tmp_path / "frame.jpg.geometric.bin"
    geometric.touch()
    assert colmap_depth_path(tmp_path, "frame.jpg") == geometric


def test_reconstruction_external_adapter_exports_real_mesh_and_reuses_completed_stage(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        Image.new("RGB", (8, 8), (index * 30, 20, 90)).save(photos / f"{index}.jpg")
    capture = tmp_path / "capture"
    prepare_capture(photos, capture, mode="3d")
    external = tmp_path / "colmap"
    external.write_text(f"#!{sys.executable}\n" + '''
import sys, shutil
from pathlib import Path
import trimesh
args = sys.argv[1:]
def option(name): return Path(args[args.index(name) + 1])
if args[0] == 'automatic_reconstructor':
    dense = option('--workspace_path') / 'dense/0'
    (dense / 'sparse').mkdir(parents=True, exist_ok=True)
    shutil.copytree(option('--image_path'), dense / 'images', dirs_exist_ok=True)
    trimesh.creation.box().export(dense / 'meshed-poisson.ply')
    (dense / 'fused.ply').write_text('fixture cloud')
    (dense / 'stereo/depth_maps').mkdir(parents=True, exist_ok=True)
elif args[0] == 'model_converter':
    target = option('--output_path')
    (target / 'cameras.txt').write_text('1 PINHOLE 8 8 4 4 4 4\\n')
    (target / 'images.txt').write_text(''.join(f'{i+1} 1 0 0 0 0 0 0 1 frame_{i:05d}.jpg\\n\\n' for i in range(3)))
else:
    raise SystemExit(2)
''')
    external.chmod(0o755)
    result = reconstruct_wall(capture, tmp_path / "reconstruction", str(external), scale_m_per_unit=2.0)
    loaded = trimesh.load_scene(result["glb_path"]).to_mesh()
    np.testing.assert_allclose(loaded.extents, [2, 2, 2])
    assert result["registered_images"] == 3
    external.unlink()  # Completed-stage reuse needs no external process.
    assert reconstruct_wall(capture, tmp_path / "reconstruction", str(external), scale_m_per_unit=2.0) == result


@pytest.mark.parametrize("fused_points, remeshed", [(40, False), (1000, True)])
def test_reconstruction_remeshes_only_a_nearly_empty_poisson_mesh(tmp_path, fused_points, remeshed):
    # The default mesh is a 12-face box. Real complete meshes have 1.9 to 5.1 faces per fused
    # point; wall A's nearly empty one had 0.003. The fallback re-meshes below 0.2.
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        Image.new("RGB", (8, 8), (index * 30, 20, 90)).save(photos / f"{index}.jpg")
    capture = tmp_path / "capture"
    prepare_capture(photos, capture, mode="3d")
    calls = tmp_path / "calls.txt"
    external = tmp_path / "colmap"
    external.write_text(f"#!{sys.executable}\n" + f'''
import sys, shutil
from pathlib import Path
import trimesh
args = sys.argv[1:]
with open({str(calls)!r}, "a") as log:
    log.write(" ".join(args) + "\\n")
def option(name): return Path(args[args.index(name) + 1])
if args[0] == 'automatic_reconstructor':
    dense = option('--workspace_path') / 'dense/0'
    (dense / 'sparse').mkdir(parents=True, exist_ok=True)
    shutil.copytree(option('--image_path'), dense / 'images', dirs_exist_ok=True)
    trimesh.creation.box().export(dense / 'meshed-poisson.ply')
    (dense / 'fused.ply').write_bytes(b'ply\\nformat binary_little_endian 1.0\\nelement vertex {fused_points}\\nend_header\\n')
    (dense / 'stereo/depth_maps').mkdir(parents=True, exist_ok=True)
elif args[0] == 'model_converter':
    target = option('--output_path')
    (target / 'cameras.txt').write_text('1 PINHOLE 8 8 4 4 4 4\\n')
    (target / 'images.txt').write_text(''.join(f'{{i+1}} 1 0 0 0 0 0 0 1 frame_{{i:05d}}.jpg\\n\\n' for i in range(3)))
elif args[0] == 'poisson_mesher':
    trimesh.creation.icosphere(subdivisions=3, radius=3).export(option('--output_path'))
else:
    raise SystemExit(2)
''')
    external.chmod(0o755)
    result = reconstruct_wall(capture, tmp_path / "reconstruction", str(external))
    commands = [line.split()[0] for line in calls.read_text().splitlines()]
    mesh = trimesh.load_scene(result["glb_path"]).to_mesh()
    if remeshed:
        assert commands == ["automatic_reconstructor", "model_converter", "poisson_mesher"]
        assert "--PoissonMeshing.trim 7" in calls.read_text()
        assert result["poisson_trim"] == 7 and result["mesh_path"].endswith("meshed-poisson-trim7.ply")
        np.testing.assert_allclose(mesh.extents, [6, 6, 6], atol=0.1)
    else:
        assert commands == ["automatic_reconstructor", "model_converter"], "a complete mesh is never re-meshed"
        assert result["poisson_trim"] == 10 and result["mesh_path"].endswith("dense/0/meshed-poisson.ply")
        np.testing.assert_allclose(mesh.extents, [1, 1, 1])


def test_annotated_glb_matching_requires_alignment_and_keeps_stable_target_ids(tmp_path):
    from hold_detection.scene.correspondence import match_annotated_glb
    mesh = trimesh.Scene()
    mesh.add_geometry(trimesh.creation.box(), node_name="blue_v5_holds.004", geom_name="hold", transform=np.eye(4))
    mesh.export(tmp_path / "marked.glb")
    matrix = tmp_path / "transform.json"
    matrix.write_text(json.dumps(np.eye(4).tolist()))
    source = tmp_path / "scene.json"
    source.write_text(json.dumps({"holds": [{"id": "ours", "position_3d": [0, 0, 0]},
                                           {"id": "far", "position_3d": [10, 0, 0]}]}))
    result = match_annotated_glb(source, tmp_path / "marked.glb", matrix, tmp_path / "matched.json")
    assert result["matched_holds"] == 1
    matched = json.loads((tmp_path / "matched.json").read_text())
    assert matched["holds"][0]["ground_truth_match"]["annotated_hold_id"] == "blue_v5_holds.004"
    assert matched["holds"][1]["ground_truth_match"] is None


def test_segmentation_reuses_completed_frame_processes_and_exports_final_scene(tmp_path, monkeypatch):
    from hold_detection.perception import models, segmentation
    from hold_detection.perception.assets import sha256
    from hold_detection.perception.segmentation import segment_capture
    source = tmp_path / "photo.jpg"
    Image.new("RGB", (20, 20), "blue").save(source)
    capture = tmp_path / "capture"
    prepared = prepare_capture(source, capture, crop_xyxy=[0.1, 0.2, 0.9, 1])
    weights = tmp_path / "sam3.pt"
    weights.write_bytes(b'external model fixture')
    type_weights = tmp_path / "types.pt"
    type_weights.write_bytes(b'external hold-type model fixture')

    class Detector:
        def detect(self, image, **settings):
            return [Detection((2, 2, 9, 9), 0.9, "hold", label_is_type=False)]

    class TypeDetector:
        def __init__(self, weights, device):
            assert weights == type_weights

        def detect(self, image, **settings):
            assert settings["imgsz"] == 640
            return [Detection((2, 2, 9, 9), 0.4, "jug")]

    class Segmenter:
        def __init__(self, weights_path, device, weights_sha256=None):
            assert weights_path == weights.resolve() and weights_sha256 == sha256(weights)

        def segment(self, source, index, output, confidence, tile_size=0, tile_overlap=0.25):
            run_inference(Path(source), Path(output), Detector(), start=index, limit=1, finalize=False)

    monkeypatch.setattr(segmentation, "FrameSegmenter", Segmenter)
    monkeypatch.setattr(models, "HoldDetector", TypeDetector)
    run = tmp_path / "run"
    segment_capture(capture, run, sam_weights=weights, type_weights=type_weights, type_imgsz=640)
    initial = export_wall_scene(run, "2d")
    assert initial["units"] == "normalized_image" and initial["up_axis"] is None
    assert initial["source_file"] == "frame_00000.jpg"
    hold = initial["holds"][0]
    assert hold["position"] == hold["position_2d_normalized"]
    assert hold["height_m"] is None and hold["protrusion_m"] is None
    assert hold["mean_color"] == [0, 0, 254]
    assert "bbox_color_fallback" in hold["flags"]
    assert initial["holds"][0]["hold_type"] == "unknown"
    assert initial["review"]["type_assignment"]["unknown_observations_by_reason"]["below_type_min_score"] == 1
    assert initial["wall"]["input_crop"] == prepared["frames"][0]["input_crop"]

    def unexpected_model(*args, **kwargs):
        raise AssertionError("A completed inference frame must not run again")

    monkeypatch.setattr(segmentation, "FrameSegmenter", unexpected_model)
    frame_path = next((run / "inference").glob("*/holds.json"))
    frame = json.loads(frame_path.read_text())
    frame["holds"][0]["route_candidate_id"] = "stale_group"
    frame_path.write_text(json.dumps(frame))
    old_overlay = frame_path.parent / "routes.jpg"
    old_overlay.touch()
    segment_capture(capture, run, sam_weights=weights, type_weights=type_weights, type_imgsz=640,
                    type_min_score=0.35)
    retuned = export_wall_scene(run, "2d")
    assert retuned["holds"][0]["id"] == initial["holds"][0]["id"]
    assert retuned["holds"][0]["hold_type"] == "jug"
    assert retuned["review"]["type_assignment"]["minimum_score"] == 0.35
    frame = json.loads(frame_path.read_text())
    assert "route_candidate_id" not in frame["holds"][0]
    assert not old_overlay.exists()
    segment_capture(capture, run, sam_weights=weights, type_weights=type_weights, type_imgsz=640)
    assert export_wall_scene(run, "2d") == initial
    assert "color_group_id" not in initial["holds"][0]
    assert "color_group_id" not in initial["observations"][0]
    assert initial["observations"][0]["mean_color"] == hold["mean_color"]
    assert (run / "inference/index.html").is_file()
    assert (run / "scene.json").is_file()
    assert not (run / "inference/scene.json").exists()
    assert not (run / "wall_scene.json").exists()
    frame = json.loads(frame_path.read_text())
    frame["holds"][0]["mask_path"] = "masks/missing.png"
    frame_path.write_text(json.dumps(frame))
    recovered = export_wall_scene(run, "2d")
    assert recovered["holds"][0]["mean_color"] == [0, 0, 254]
    assert "bbox_color_fallback" in recovered["holds"][0]["flags"]
    assert recovered["observations"][0]["mask_path"] is None
    with pytest.raises(ValueError, match="settings changed"):
        segment_capture(capture, run, sam_weights=weights, type_weights=type_weights, type_imgsz=1024)


def test_batch_inference_can_resume_a_slice_without_finalizing(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in ["a.jpg", "b.jpg"]:
        Image.new("RGB", (20, 20), "blue").save(images / name)

    class Detector:
        def detect(self, image, **settings):
            return [Detection((2, 2, 9, 9), 0.9, "hold", label_is_type=False)]

    output = tmp_path / "run/inference"
    summary = run_inference(images, output, Detector(), start=1, limit=1, finalize=False)
    assert summary["frame_count"] == 1
    assert Path(summary["frames"][0]["source_image"]).name == "b.jpg"
    assert not (output / "scene.json").exists()
    scene = export_wall_scene(tmp_path / "run", "2d")
    assert len(scene["holds"]) == 1
    assert json.loads((tmp_path / "run/scene.json").read_text()) == scene


@pytest.mark.parametrize("mode,stages", [("2d", ["prepare", "segment", "export"]),
                                        ("3d", ["prepare", "reconstruct", "segment", "export"])])
def test_sbatch_submission_orders_stages_with_afterok_dependencies(tmp_path, mode, stages):
    binary = tmp_path / "sbatch"
    log = tmp_path / "jobs.jsonl"
    binary.write_text(f"#!{sys.executable}\nimport json,sys\nfrom pathlib import Path\np=Path({str(log)!r})\n"
                      "rows=p.read_text().splitlines() if p.exists() else []\n"
                      "with p.open('a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\nprint(100+len(rows))\n")
    binary.chmod(0o755)
    result = subprocess.run(["bash", str(ROOT / "scripts/slurm/submit_wall.sh")], env={
        **os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "DEMO_PROJECT": str(ROOT), "DEMO_SOURCE": "/fake/wall.mov", "DEMO_RUN": "/fake/run",
        "DEMO_PYTHON": "/fake/python", "DEMO_SAM_WEIGHTS": "/fake/sam3.pt", "DEMO_MODE": mode,
    }, capture_output=True, text=True, check=True)
    jobs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(jobs) == len(stages)
    for index, stage in enumerate(stages):
        assert f"--export=ALL,DEMO_STAGE={stage}" in jobs[index]
        if index:
            assert f"--dependency=afterok:{99 + index}" in jobs[index]
    assert "JSON export" in result.stdout
