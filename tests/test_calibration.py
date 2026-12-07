"""Up from the phone's gravity reading and metric scale from the wall's bolt-hole grid."""

import json
import struct

import numpy as np
from PIL import Image, ImageDraw
import pytest

from hold_detection.capture import prepare_capture
from hold_detection.capture.gravity import apple_acceleration, gravity_in_image, photo_acceleration
from hold_detection.reconstruction.bolt_grid import bolt_grid_scale
from hold_detection.reconstruction.orientation import gravity_up
from hold_detection.scene.export import bolt_scale, capture_gravity, wall_orientation


def maker_note(acceleration: list[float]) -> bytes:
    """
    Build Apple MakerNote bytes holding one acceleration vector, laid out like an iPhone's.

    Args:
        acceleration (list[float]): the x, y, z reading in g.

    Returns:
        bytes: the MakerNote.
    """
    header = b"Apple iOS\0" + b"\x00\x01" + b"MM"
    entries = [(0x0001, 9, 1, 14), (0x0008, 10, 3, 0)]
    data_offset = len(header) + 2 + 12 * len(entries) + 4
    body = struct.pack(">H", len(entries))
    for tag, kind, count, value in entries:
        body += struct.pack(">HHII", tag, kind, count, data_offset if tag == 0x0008 else value)
    body += b"\0\0\0\0"
    data = b"".join(struct.pack(">ii", round(value * 1_000_000), 1_000_000) for value in acceleration)
    return header + body + data


def iphone_jpeg(path, acceleration: list[float], size: tuple[int, int] = (300, 400)) -> None:
    """
    Save a JPEG whose EXIF carries an Apple MakerNote acceleration vector.

    Args:
        path (Path): where to save it.
        acceleration (list[float]): the reading in g.
        size (tuple[int, int]): the image width and height.
    """
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x927C] = maker_note(acceleration)
    Image.new("RGB", size, (120, 120, 120)).save(path, exif=exif)


def test_reads_the_apple_acceleration_vector_from_a_jpeg(tmp_path):
    iphone_jpeg(tmp_path / "photo.jpg", [0.019, -0.995, 0.086])
    with Image.open(tmp_path / "photo.jpg") as image:
        assert photo_acceleration(image) == pytest.approx([0.019, -0.995, 0.086])
    assert apple_acceleration(b"Nikon\0") is None
    assert apple_acceleration(maker_note([0, -1, 0])[:30]) is None


def test_gravity_follows_the_way_the_phone_was_held():
    # Portrait, camera tilted up: gravity points down the image and away from the view direction.
    portrait = gravity_in_image([0.0, -0.97, 0.24], 3024, 4032)
    assert portrait == pytest.approx(np.array([0.0, 0.97, -0.24]) / np.hypot(0.97, 0.24))
    # Landscape with the phone's top to the left, as on wall A's green V3 photo.
    landscape = gravity_in_image([-1.0, 0.0, 0.1], 4032, 3024)
    assert landscape == pytest.approx(np.array([0.0, 1.0, -0.1]) / np.hypot(1.0, 0.1))
    upside_down = gravity_in_image([0.0, 1.0, 0.0], 3024, 4032)
    assert upside_down == pytest.approx([0.0, 1.0, 0.0])
    assert gravity_in_image([-1.0, 0.0, 0.1], 3024, 4032) is None  # Landscape reading, portrait image.
    assert gravity_in_image([0.0, -0.5, 0.0], 3024, 4032) is None  # The phone was moving.
    assert gravity_in_image([0.0, 0.1, -0.99], 3024, 4032) is None  # Pointing at the floor.


def test_capture_records_gravity_in_the_upright_frame(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    iphone_jpeg(photos / "a_iphone.jpg", [0.0, -1.0, 0.2])
    Image.new("RGB", (300, 400), (120, 120, 120)).save(photos / "b_plain.jpg")
    Image.new("RGB", (300, 400), (120, 120, 120)).save(photos / "c_plain.jpg")
    manifest = prepare_capture(photos, tmp_path / "capture", mode="3d")
    gravity = [frame["gravity_camera"] for frame in manifest["frames"]]
    assert gravity[0] == pytest.approx(np.array([0.0, 1.0, -0.2]) / np.hypot(1.0, 0.2))
    assert gravity[1:] == [None, None]


def camera_looking(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """
    Build a COLMAP world-to-camera rotation for a level, unrolled camera.

    Args:
        forward (np.ndarray): the view direction in world coordinates.
        up (np.ndarray): the world up direction.

    Returns:
        np.ndarray: rows are the camera's right, down and forward axes in world coordinates.
    """
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return np.array([right, np.cross(forward, right), forward])


def test_up_from_gravity_of_registered_photos():
    up = np.array([0.1, -0.9, 0.2])
    up /= np.linalg.norm(up)
    cameras, gravity = {}, {}
    for index, forward in enumerate([[0, 0.3, 1], [0.5, 0.1, 1], [-0.4, 0.4, 1]]):
        rotation = camera_looking(np.array(forward, dtype=float), up)
        name = f"frame_{index}.jpg"
        cameras[name] = {"rotation": rotation.tolist()}
        gravity[name] = (rotation @ -up).tolist()
    gravity["unregistered.jpg"] = [0, 1, 0]
    gravity["frame_9.jpg"] = None
    result = gravity_up(cameras, gravity)
    assert result["status"] == "calibrated" and result["source"] == "photo_gravity"
    assert result["up_vector"] == pytest.approx(up.tolist())
    assert [photo["image"] for photo in result["photos"]] == sorted(cameras)

    tilt = np.radians(8)
    gravity["frame_2.jpg"] = (np.array(gravity["frame_2.jpg"]) @ np.array(
        [[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])).tolist()
    disagreeing = gravity_up(cameras, gravity)
    assert disagreeing["status"] == "manual_required" and disagreeing["up_vector"] is None
    assert gravity_up(cameras, {"frame_0.jpg": None}) is None


def test_export_prefers_gravity_and_falls_back_to_camera_poses(tmp_path):
    up = np.array([0.0, -1.0, 0.0])
    rotation = camera_looking(np.array([0.0, 0.0, 1.0]), up)
    cameras = {"frame_00000.jpg": {"rotation": rotation.tolist()}}
    (tmp_path / "capture").mkdir()
    frames = [{"path": "images/frame_00000.jpg", "source": "x.jpg", "gravity_camera": (rotation @ -up).tolist()}]
    (tmp_path / "capture/capture.json").write_text(json.dumps({"frames": frames}))
    assert capture_gravity(tmp_path) == {"frame_00000.jpg": [0.0, 1.0, 0.0]}
    orientation = wall_orientation(tmp_path, cameras, {})
    assert orientation["source"] == "photo_gravity" and orientation["up_vector"] == pytest.approx(up.tolist())

    frames[0]["gravity_camera"] = None
    (tmp_path / "capture/capture.json").write_text(json.dumps({"frames": frames}))
    fallback = wall_orientation(tmp_path, cameras, {})
    assert fallback["source"] == "camera_poses" and "gravity" not in fallback

    unscaled = {"scale_m_per_unit": None}
    result = bolt_scale(unscaled, cameras, fallback, 0.1524)
    assert result["scale_calibration"]["reason"] == "up_direction_unknown"
    assert result["scale_m_per_unit"] is None
    assert bolt_scale(unscaled, cameras, fallback, None) is unscaled


def write_grid_frame(folder, name: str, spacing: float, angle_deg: float, rng: np.random.Generator) -> dict:
    """
    Render a camera facing a flat wall with a bolt-hole grid, with its COLMAP depth map.

    The camera sits at the origin looking along +z at a wall 4 units away, with world up = -y.

    Args:
        folder (Path): where the image and depth map go.
        name (str): the image name.
        spacing (float): the grid spacing in reconstruction units.
        angle_deg (float): the grid's turn from horizontal rows, in degrees.
        rng (np.random.Generator): random generator for stray dots.

    Returns:
        dict: the camera, as read_colmap_cameras gives it.
    """
    width, height, focal, distance = 1280, 960, 800.0, 4.0
    camera = {"width": width, "height": height, "fx": focal, "fy": focal, "cx": width / 2, "cy": height / 2,
              "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0]}
    image = Image.new("L", (width, height), 180)
    draw = ImageDraw.Draw(image)
    turn = np.radians(angle_deg)
    axes = spacing * np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    for i in range(-20, 21):
        for j in range(-20, 21):
            x, y = i * axes[0] + j * axes[1]
            u, v = focal * x / distance + width / 2, focal * y / distance + height / 2
            if 10 < u < width - 10 and 10 < v < height - 10:
                draw.ellipse([u - 3, v - 3, u + 3, v + 3], fill=20)
    for u, v in rng.uniform([10, 10], [width - 10, height - 10], size=(150, 2)):
        draw.ellipse([u - 2.5, v - 2.5, u + 2.5, v + 2.5], fill=30)
    image.save(folder / name)
    depth = np.full((height, width), distance, dtype="<f4")
    (folder / f"{name}.geometric.bin").write_bytes(f"{width}&{height}&1&".encode() + depth.tobytes())
    return camera


@pytest.mark.parametrize(("angle_deg", "grid_type", "spacing_m"),
                         [(0.0, "horizontal_rows", 0.1524), (45.0, "diagonal", 0.165)])
def test_bolt_grid_gives_the_scale_for_square_and_diagonal_grids(tmp_path, angle_deg, grid_type, spacing_m):
    rng = np.random.default_rng(1)
    spacing_units = 0.3
    cameras = {"frame.jpg": write_grid_frame(tmp_path, "frame.jpg", spacing_units, angle_deg, rng)}
    result = bolt_grid_scale(cameras, tmp_path, tmp_path, [0.0, -1.0, 0.0], 0.1524, 0.165)
    assert result["status"] == "calibrated"
    assert result["grid_type"] == grid_type and result["spacing_m"] == spacing_m
    assert result["scale_m_per_unit"] == pytest.approx(spacing_m / spacing_units, rel=0.01)
    assert abs(abs(result["grid_angle_deg"]) - angle_deg) < 2


def test_bolt_grid_reports_no_scale_without_a_grid(tmp_path):
    rng = np.random.default_rng(2)
    cameras = {"frame.jpg": write_grid_frame(tmp_path, "frame.jpg", 50.0, 0.0, rng)}
    result = bolt_grid_scale(cameras, tmp_path, tmp_path, [0.0, -1.0, 0.0], 0.1524)
    assert result["status"] == "not_found" and result["scale_m_per_unit"] is None
    with pytest.raises(ValueError):
        bolt_grid_scale(cameras, tmp_path, tmp_path, [0.0, -1.0, 0.0], 0.0)
