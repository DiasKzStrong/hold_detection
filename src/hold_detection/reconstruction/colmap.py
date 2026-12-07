"""COLMAP reconstruction, calibrated depth lifting and explicit metric scale."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def colmap_depth_path(directory, image):
    """Prefer geometric depth and fall back to the photometric output of fast presets."""
    directory = Path(directory)
    geometric = directory / f"{image}.geometric.bin"
    return geometric if geometric.is_file() else directory / f"{image}.photometric.bin"


def read_colmap_depth(path):
    """Decode COLMAP's width&height&channels& float32 depth-map format."""
    with Path(path).open("rb") as stream:
        fields = []
        while len(fields) < 3:
            field = bytearray()
            while True:
                character = stream.read(1)
                if not character:
                    raise ValueError("Truncated COLMAP depth header")
                if character == b"&":
                    break
                field.extend(character)
                if len(field) > 20:
                    raise ValueError("Invalid COLMAP depth header")
            fields.append(int(field))
        width, height, channels = fields
        values = np.fromfile(stream, dtype="<f4")
    if channels != 1 or width < 1 or height < 1 or len(values) != width * height:
        raise ValueError("Expected a complete single-channel COLMAP depth map")
    return values.reshape((width, height), order="F").T


def read_colmap_cameras(folder):
    """Read undistorted intrinsics and world-to-camera poses, including blank track lines."""
    folder = Path(folder)
    cameras = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        camera_id, model, width, height, *parameters = line.split()
        p = list(map(float, parameters))
        if model == "PINHOLE":
            fx, fy, cx, cy = p
        elif model == "SIMPLE_PINHOLE":
            fx, cx, cy = p
            fy = fx
        else:
            raise ValueError(f"Expected undistorted PINHOLE cameras, received {model}")
        cameras[int(camera_id)] = {"width": int(width), "height": int(height),
                                   "fx": fx, "fy": fy, "cx": cx, "cy": cy}
    images, tracks = {}, False
    for line in (folder / "images.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        if tracks:
            tracks = False
            continue
        if not line.strip():
            continue
        tokens = line.split(maxsplit=9)
        if len(tokens) != 10:
            raise ValueError("Malformed COLMAP image pose")
        _, qw, qx, qy, qz, tx, ty, tz, camera_id, name = tokens
        rotation = Rotation.from_quat(list(map(float, [qx, qy, qz, qw]))).as_matrix()
        images[name] = {**cameras[int(camera_id)], "rotation": rotation.tolist(),
                        "translation": list(map(float, [tx, ty, tz]))}
        tracks = True
    return images


# COLMAP's automatic reconstructor meshes with Poisson trim 10. On sparse dense clouds, such as
# 1024 x 768 Polycam keyframes, that trims away nearly every face (wall A: 1,250 faces from
# 487,675 points). Complete meshes have 1.9-2.5 faces per fused point, so below this ratio the
# cloud is meshed again with the lower trim.
MIN_FACES_PER_FUSED_POINT = 0.2
FALLBACK_POISSON_TRIM = 7


def ply_vertex_count(path):
    """
    Read the vertex count from a PLY file's header.

    Args:
        path (Path): the PLY file.

    Returns:
        int: the number of vertices, or 0 when the header has none.
    """
    with open(path, "rb") as stream:
        for line in stream:
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.strip() == b"end_header":
                break
    return 0


def reconstruct_wall(capture, output, colmap="colmap", quality="medium", scale_m_per_unit=None, scale_reference=None):
    """Run resumable COLMAP SfM/MVS and export its mesh with trimesh."""
    import trimesh
    capture, output = Path(capture).resolve(), Path(output).resolve()
    manifest = json.loads((capture / "capture.json").read_text())
    if manifest["settings"]["mode"] != "3d":
        raise ValueError("Reconstruction requires a 3D capture")
    if quality not in {"low", "medium", "high", "extreme"}:
        raise ValueError("Unknown COLMAP quality")
    if scale_m_per_unit is not None and (not np.isfinite(scale_m_per_unit) or scale_m_per_unit <= 0):
        raise ValueError("Metric scale must be finite and positive")
    reference = json.loads(Path(scale_reference).read_text()) if scale_reference else None
    if reference is not None and scale_m_per_unit is not None:
        raise ValueError("Supply a known-length reference or an explicit scale, not both")
    settings = {"capture": str(capture), "capture_identity": manifest["settings"]["identity"],
                "quality": quality, "scale_m_per_unit": scale_m_per_unit, "scale_reference": reference}
    output.mkdir(parents=True, exist_ok=True)
    spec = output / "settings.json"
    if spec.exists() and json.loads(spec.read_text()) != settings:
        raise ValueError("Reconstruction settings changed; choose another output")
    if not spec.exists() and any(output.iterdir()):
        raise FileExistsError("Reconstruction output contains unrelated files")
    spec.write_text(json.dumps(settings, indent=2) + "\n")
    completed = output / "reconstruction.json"
    if completed.exists():
        result = json.loads(completed.read_text())
        if all(Path(result[key]).exists() for key in ["mesh_path", "glb_path", "image_source", "camera_model"]):
            return result
        raise ValueError("Completed reconstruction has missing artifacts")
    executable = shutil.which(str(colmap))
    if not executable:
        raise RuntimeError("COLMAP executable not found. Run the 3D setup in the Colab notebook "
                           "or pass a CUDA-enabled executable with --colmap.")

    environment = os.environ.copy()
    environment.setdefault("QT_QPA_PLATFORM", "offscreen")

    def command(arguments, name):
        with (output / f"{name}.log").open("a") as log:
            result = subprocess.run([executable, *map(str, arguments)], stdout=log,
                                    stderr=subprocess.STDOUT, env=environment)
        if result.returncode:
            raise RuntimeError(f"COLMAP {name} failed ({result.returncode}); inspect {output / (name + '.log')}")

    command(["automatic_reconstructor", "--workspace_path", output,
             "--image_path", manifest["image_source"], "--data_type",
             "video" if manifest["input_kind"] == "video" else "individual",
             "--quality", quality, "--use_gpu", "1", "--dense", "1", "--mesher", "poisson"], "reconstruct")
    # Keep one connected reconstruction; never mix coordinates from disconnected SfM components.
    models = sorted(p for p in (output / "dense").glob("*") if (p / "meshed-poisson.ply").is_file())
    if not models:
        raise RuntimeError("COLMAP produced no dense mesh; inspect overlap, sharpness and reconstruct.log")
    dense = max(models, key=lambda p: (p / "fused.ply").stat().st_size)
    text = dense / "cameras_text"
    text.mkdir(exist_ok=True)
    command(["model_converter", "--input_path", dense / "sparse",
             "--output_path", text, "--output_type", "TXT"], "export_cameras")
    cameras = read_colmap_cameras(text)
    if len(cameras) < 3:
        raise RuntimeError("Fewer than three images registered in the selected COLMAP component")
    mesh_path = dense / "meshed-poisson.ply"
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    remeshed = len(mesh.faces) < MIN_FACES_PER_FUSED_POINT * ply_vertex_count(dense / "fused.ply")
    if remeshed:
        mesh_path = dense / f"meshed-poisson-trim{FALLBACK_POISSON_TRIM}.ply"
        command(["poisson_mesher", "--input_path", dense / "fused.ply", "--output_path", mesh_path,
                 "--PoissonMeshing.trim", FALLBACK_POISSON_TRIM], "remesh")
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if not len(mesh.vertices) or not len(mesh.faces):
        raise RuntimeError("Reconstructed mesh is empty")
    if reference is not None:
        name = reference["image"]
        depth = read_colmap_depth(colmap_depth_path(dense / "stereo/depth_maps", name))
        scale_m_per_unit = scale_from_reference(depth, cameras[name], reference)
    if scale_m_per_unit is not None:
        mesh.apply_scale(scale_m_per_unit)
    glb = output / "wall.glb"
    mesh.export(glb)
    result = {"schema_version": "1.0", "method": "colmap_sfm_mvs_poisson",
              "image_source": str(dense / "images"), "camera_model": str(text),
              "depth_directory": str(dense / "stereo/depth_maps"),
              "mesh_path": str(mesh_path), "glb_path": str(glb),
              "poisson_trim": FALLBACK_POISSON_TRIM if remeshed else 10,
              "registered_images": len(cameras), "capture_images": len(manifest["frames"]),
              "registered_image_names": sorted(cameras), "component_count": len(models),
              "scale_m_per_unit": scale_m_per_unit,
              "scale_reference": reference,
              "coordinate_frame": "colmap_world", "up_axis": None,
              "units": "meters" if scale_m_per_unit is not None else "arbitrary",
              "limitations": ["single_connected_component", "gravity_not_estimated", "occluded_grip_geometry_unknown"]}
    completed.write_text(json.dumps(result, indent=2) + "\n")
    return result


def reference_camera_points(depth, camera, pixels, require_support=False):
    """Unproject two reference pixels in the undistorted camera frame."""
    pixels = np.asarray(pixels, dtype=float)
    if pixels.shape != (2, 2) or not np.isfinite(pixels).all():
        raise ValueError("Expected two finite reference pixels")
    positions = []
    for x, y in pixels:
        if not 0 <= x < camera["width"] or not 0 <= y < camera["height"]:
            raise ValueError("Reference pixels lie outside the undistorted image")
        row, column = int(y * depth.shape[0] / camera["height"]), int(x * depth.shape[1] / camera["width"])
        z = float(depth[row, column])
        if not np.isfinite(z) or z <= 0:
            raise ValueError("Reference has no valid stereo depth at a clicked point")
        if require_support:
            patch = depth[max(0, row - 1):row + 2, max(0, column - 1):column + 2]
            agreeing = np.isfinite(patch) & (np.abs(patch - z) <= 0.05 * z)
            if np.count_nonzero(agreeing) < max(3, patch.size // 2 + 1):
                raise ValueError("Reference depth is inconsistent near a clicked point; choose another point or frame")
        positions.append([(x - camera["cx"]) * z / camera["fx"],
                          (y - camera["cy"]) * z / camera["fy"], z])
    return np.asarray(positions)


def scale_from_reference(depth, camera, reference):
    """Calibrate from two undistorted-image pixels on a visible known-length reference."""
    first, second = reference_camera_points(
        depth, camera, [reference["point_a_px"], reference["point_b_px"]],
    )
    length = float(np.linalg.norm(second - first))
    distance_m = float(reference["distance_m"])
    if length <= 1e-9 or not np.isfinite(distance_m) or distance_m <= 0:
        raise ValueError("Reference length must be finite and positive with distinct endpoints")
    return distance_m / length


# Most hold masks have stereo depths within a few percent of their median, but about one in ten
# also covers pixels that see the wall or room far behind, mostly along the mask's border (wall C,
# 2026-12-06: the 99th percentile reached 4x the median depth). One such pixel stretched a hold's
# lifted extent by metres. Keep depths within this many robust standard deviations of the median,
# or within this fraction of it, whichever is wider.
DEPTH_OUTLIER_SIGMAS = 4.0
DEPTH_OUTLIER_MIN_FRACTION = 0.10
# A few masks have no consistent depth at all: their robust depth spread is a large share of the
# depth (wall C: median 1.2%, 95th percentile 5%, 99th percentile 43%). Such a lift is noise
# and spans many metres, so it is dropped.
MAX_RELATIVE_DEPTH_SPREAD = 0.10
# A hold reaches no deeper, front to back, than about its width, so depths are also kept within
# this many mask widths of the median. Without it, holds on walls 5-10 m away, where stereo noise
# is a few percent of the depth, were lifted 1-2 m deep.
MAX_DEPTH_BAND_WIDTHS = 1.0
# Extents span these quantiles of the lifted points, so a few stray points don't set them.
EXTENT_QUANTILES = (0.02, 0.98)


def robust_extent(points):
    """
    Measure the spread of points per axis between the EXTENT_QUANTILES.

    Args:
        points (np.ndarray): N x D points.

    Returns:
        np.ndarray: the D spreads.
    """
    low, high = np.quantile(points, EXTENT_QUANTILES, axis=0)
    return high - low


def lift_mask(depth, mask, camera, maximum_samples=128):
    """
    Lift a mask in undistorted image coordinates through visible multiview stereo depth.

    Depths far from the mask's median depth are dropped first (see DEPTH_OUTLIER_SIGMAS), and a
    mask without consistent depth is not lifted (see MAX_RELATIVE_DEPTH_SPREAD).

    Args:
        depth (np.ndarray): the frame's depth map.
        mask (np.ndarray): the hold mask in undistorted-image pixels.
        camera (dict): the frame's camera from read_colmap_cameras.
        maximum_samples (int): the most lifted points to keep as samples.

    Returns:
        dict | None: position, extent, samples, local wall normal and protrusion, or None when
            fewer than three mask pixels have usable, consistent depth.
    """
    depth = np.asarray(depth, dtype=float)
    resized = np.asarray(Image.fromarray(np.uint8(mask) * 255).resize(
        (depth.shape[1], depth.shape[0]), Image.Resampling.NEAREST)) > 0
    valid_depth = np.isfinite(depth) & (depth > 0)
    selected = resized & valid_depth
    valid_count = np.count_nonzero(selected)
    if valid_count < 3:
        return None
    depths = depth[selected]
    middle = float(np.median(depths))
    sigma = 1.4826 * float(np.median(np.abs(depths - middle)))
    if sigma > MAX_RELATIVE_DEPTH_SPREAD * middle:
        return None
    rows, columns = np.nonzero(resized.any(axis=1))[0], np.nonzero(resized.any(axis=0))[0]
    # The mask's width at its median depth, in reconstruction units.
    width = middle * max((columns[-1] - columns[0] + 1) * camera["width"] / depth.shape[1] / camera["fx"],
                         (rows[-1] - rows[0] + 1) * camera["height"] / depth.shape[0] / camera["fy"])
    band = min(max(DEPTH_OUTLIER_SIGMAS * sigma, DEPTH_OUTLIER_MIN_FRACTION * middle),
               max(MAX_DEPTH_BAND_WIDTHS * width, 0.02 * middle))
    with np.errstate(invalid="ignore"):
        selected &= np.abs(depth - middle) <= band
    if np.count_nonzero(selected) < 3:
        return None

    # Work inside the mask's bounding box, widened by the ring's 4-pixel dilation plus one, so
    # the results match the full image while touching far fewer pixels.
    top, left = max(0, rows[0] - 5), max(0, columns[0] - 5)
    bottom, right = min(depth.shape[0], rows[-1] + 6), min(depth.shape[1], columns[-1] + 6)
    window = (slice(top, bottom), slice(left, right))

    def points(selection):
        y, x = np.nonzero(selection)
        y, x = y + top, x + left
        z = depth[window][selection]
        pixels_x = (x + 0.5) * camera["width"] / depth.shape[1]
        pixels_y = (y + 0.5) * camera["height"] / depth.shape[0]
        cam = np.column_stack([(pixels_x - camera["cx"]) * z / camera["fx"],
                               (pixels_y - camera["cy"]) * z / camera["fy"], z])
        # COLMAP X_camera = R * X_world + t; row-vector inverse is (X_camera - t) * R.
        return (cam - np.asarray(camera["translation"])) @ np.asarray(camera["rotation"])

    cloud = points(selected[window])
    from scipy.ndimage import binary_dilation
    ring = binary_dilation(resized[window], iterations=4) & ~resized[window] & valid_depth[window]
    normal, protrusion = None, None
    if np.count_nonzero(ring) >= 6:
        wall = points(ring)
        center = np.median(wall, axis=0)
        _, _, axes = np.linalg.svd(wall - center, full_matrices=False)
        vector = axes[-1]
        camera_center = -np.asarray(camera["translation"]) @ np.asarray(camera["rotation"])
        if np.dot(vector, camera_center - center) < 0:
            vector = -vector
        normal = vector.tolist()
        protrusion = max(0.0, float(np.quantile((cloud - center) @ vector, 0.95)))
    indices = np.linspace(0, len(cloud) - 1, min(len(cloud), maximum_samples), dtype=int)
    return {"position": np.median(cloud, axis=0).tolist(),
            "extent": robust_extent(cloud).tolist(), "samples": cloud[indices].tolist(),
            "wall_normal": normal, "protrusion": protrusion,
            "depth_valid_fraction": float(valid_count / max(1, np.count_nonzero(resized))),
            "depth_outlier_fraction": float(1 - np.count_nonzero(selected) / valid_count),
            "method": "colmap_masked_depth_unprojection"}
