"""
Find the reconstruction's metric scale from the wall's bolt-hole (T-nut) grid.

Climbing walls carry a regular grid of bolt holes, which show up as small dark dots in photos.
Each dot is lifted to 3D through the multiview stereo depth, and the distance from each hole to
its nearest neighbours is measured in reconstruction units. The gym's known nearest-neighbour
spacing divided by that distance is the scale.

The test gym has two patterns, each with its own spacing: a square grid with horizontal rows
(wall C) and a diagonal grid, with staggered rows (wall A). The measurement finds the grid's angle
and uses the spacing of that pattern. Measured against the metric Polycam scans: wall C's
nearest-neighbour spacing is 15.2-15.8 cm, which fits 15.24 cm; wall A's is about 16.5 cm. The
scans themselves are aligned only to about 2-3%.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from .colmap import colmap_depth_path, read_colmap_depth

# Dot detection, for undistorted frames of about 1000-1600 pixels.
BACKGROUND_WINDOW_PX = 15
MIN_CONTRAST = 50
MIN_BACKGROUND = 60
DOT_AREA_PX = (6, 150)
MAX_DOT_EXTENT_PX = 14
# Lifting and the neighbour search. Eight neighbours reach the grid's two nearest rings.
DEPTH_WINDOW_PX = 4
NEIGHBOURS = 8
PLANE_NEIGHBOURS = 12
MAX_OUT_OF_PLANE = 0.15
MIN_STEP_PX = 8
# The spacing is read from a histogram of log distances, then refined within PEAK_WINDOW of a peak.
LOG_BIN = 0.015
PEAK_CANDIDATES = 5
PEAK_WINDOW = 0.06
MIN_PAIRS_PER_DIRECTION = 30
# How strongly the steps near the peak follow two perpendicular directions (1 = perfectly).
MIN_GRID_ALIGNMENT = 0.3
# Random dots can line up by chance when there are few steps. For random directions,
# n * alignment^2 is about exponentially distributed with mean 1; each step is counted from both
# of its holes, hence n / 2. Requiring 20 makes a chance grid about e^-20 unlikely.
MIN_GRID_EVIDENCE = 20
MAX_DIRECTION_DISAGREEMENT = 0.06
# Grids turned further than this from horizontal rows count as diagonal grids.
DIAGONAL_GRID_MIN_ANGLE_DEG = 22.5


def find_bolt_holes(gray: np.ndarray) -> np.ndarray:
    """
    Find small, roughly round dark dots on a lighter wall.

    Args:
        gray (np.ndarray): a grayscale image as an H x W float array.

    Returns:
        np.ndarray: N x 2 dot centres as (x, y) pixels.
    """
    # A grey closing fills dark spots smaller than the window: the black top-hat.
    background = ndimage.grey_closing(gray, size=BACKGROUND_WINDOW_PX)
    dark = (background - gray > MIN_CONTRAST) & (background > MIN_BACKGROUND)
    labels, count = ndimage.label(dark)
    if not count:
        return np.zeros((0, 2))
    sizes = ndimage.sum(dark, labels, range(1, count + 1))
    centres = ndimage.center_of_mass(dark, labels, range(1, count + 1))
    holes = []
    for size, box, (row, column) in zip(sizes, ndimage.find_objects(labels), centres):
        height, width = box[0].stop - box[0].start, box[1].stop - box[1].start
        if (DOT_AREA_PX[0] <= size <= DOT_AREA_PX[1] and max(height, width) <= MAX_DOT_EXTENT_PX
                and max(height, width) <= 2 * min(height, width) and size >= 0.4 * height * width):
            holes.append((column, row))
    return np.asarray(holes, dtype=float).reshape(-1, 2)


def lift_pixels(pixels: np.ndarray, depth: np.ndarray, camera: dict) -> np.ndarray:
    """
    Lift undistorted-image pixels to reconstruction coordinates with the median nearby depth.

    Args:
        pixels (np.ndarray): N x 2 (x, y) pixels in the undistorted image.
        depth (np.ndarray): the frame's depth map.
        camera (dict): the frame's camera from read_colmap_cameras.

    Returns:
        np.ndarray: N x 3 points; rows without enough valid depth are NaN.
    """
    points = np.full((len(pixels), 3), np.nan)
    scale_x, scale_y = depth.shape[1] / camera["width"], depth.shape[0] / camera["height"]
    rotation, translation = np.asarray(camera["rotation"]), np.asarray(camera["translation"])
    for index, (x, y) in enumerate(pixels):
        row, column = int(y * scale_y), int(x * scale_x)
        window = depth[max(0, row - DEPTH_WINDOW_PX):row + DEPTH_WINDOW_PX + 1,
                       max(0, column - DEPTH_WINDOW_PX):column + DEPTH_WINDOW_PX + 1]
        valid = window[np.isfinite(window) & (window > 0)]
        if len(valid) < max(10, window.size // 2 + 1):
            continue
        z = float(np.median(valid))
        # Pixel centres, as in lift_mask.
        cam = np.array([(x + 0.5 - camera["cx"]) * z / camera["fx"],
                        (y + 0.5 - camera["cy"]) * z / camera["fy"], z])
        points[index] = (cam - translation) @ rotation
    return points


def grid_steps(points: np.ndarray, pixels: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Collect the steps from each hole to its nearest neighbours on the local wall plane.

    Args:
        points (np.ndarray): N x 3 hole positions from one frame.
        pixels (np.ndarray): N x 2 image positions of the same holes.
        up (np.ndarray): the unit up vector in reconstruction coordinates.

    Returns:
        tuple[np.ndarray, np.ndarray]: step lengths, and step angles in radians on the wall plane,
            measured from the horizontal toward up.
    """
    if len(points) < PLANE_NEIGHBOURS + 1:
        return np.zeros(0), np.zeros(0)
    _, neighbours = cKDTree(points).query(points, k=PLANE_NEIGHBOURS + 1)
    lengths, angles = [], []
    for index, near in enumerate(neighbours):
        local = points[near]
        _, _, axes = np.linalg.svd(local - local.mean(axis=0), full_matrices=False)
        normal = axes[2]
        horizontal = np.cross(up, normal)
        if np.linalg.norm(horizontal) < 0.5:  # A floor-like patch.
            continue
        horizontal /= np.linalg.norm(horizontal)
        upward = np.cross(normal, horizontal)
        for other in near[1:NEIGHBOURS + 1]:
            if np.linalg.norm(pixels[other] - pixels[index]) < MIN_STEP_PX:
                continue  # One hole found twice.
            step = points[other] - points[index]
            length = float(np.linalg.norm(step))
            if length <= 0 or abs(step @ normal) > MAX_OUT_OF_PLANE * length:
                continue
            lengths.append(length)
            angles.append(float(np.arctan2(step @ upward, step @ horizontal)))
    return np.asarray(lengths), np.asarray(angles)


def lattice_spacing(lengths: np.ndarray, angles: np.ndarray) -> dict:
    """
    Find the grid's nearest-neighbour spacing and angle from the steps between holes.

    The candidates are the strongest peaks of the step lengths. A grid ring's steps follow four
    directions 90 degrees apart, while stray dots add steps of any length and direction. The
    spacing is the shortest candidate whose steps follow a grid; the next ring, at 1.41 times
    the spacing and turned 45 degrees, also follows one.

    Args:
        lengths (np.ndarray): step lengths in reconstruction units.
        angles (np.ndarray): step angles in radians from the horizontal.

    Returns:
        dict: "spacing" (reconstruction units) or None with a "reason", the grid angle, the
            spacing measured along each of the grid's two directions and their step counts.
    """
    result = {"spacing": None, "grid_angle_deg": None, "grid_alignment": None,
              "spacing_first_direction": None, "spacing_second_direction": None,
              "pairs_first_direction": 0, "pairs_second_direction": 0}
    if len(lengths) < 2 * MIN_PAIRS_PER_DIRECTION:
        return dict(result, reason="too_few_bolt_holes")
    logs = np.log(lengths)
    edges = np.arange(logs.min(), logs.max() + 2 * LOG_BIN, LOG_BIN)
    counts, edges = np.histogram(logs, bins=edges)
    smooth = np.convolve(counts, np.ones(3), mode="same")
    peaks = [i for i in range(len(smooth))
             if smooth[i] > 0 and smooth[i] >= smooth[max(0, i - 1)] and smooth[i] >= smooth[min(len(smooth) - 1, i + 1)]]
    peaks = sorted(peaks, key=lambda i: smooth[i], reverse=True)[:PEAK_CANDIDATES]
    rings = []
    for i in peaks:
        peak = float(np.exp((edges[i] + edges[i + 1]) / 2))
        near = np.abs(lengths / peak - 1) <= PEAK_WINDOW
        # Four-fold symmetry: a square grid's steps share one direction modulo 90 degrees.
        resultant = np.mean(np.exp(4j * angles[near]))
        count = np.count_nonzero(near)
        if (abs(resultant) >= MIN_GRID_ALIGNMENT and count >= 2 * MIN_PAIRS_PER_DIRECTION
                and count / 2 * abs(resultant) ** 2 >= MIN_GRID_EVIDENCE):
            rings.append((peak, near, resultant))
    if not rings:
        return dict(result, reason="grid_not_found")
    _, near, resultant = min(rings, key=lambda ring: ring[0])
    angle = float(np.angle(resultant) / 4)
    result.update(grid_angle_deg=round(float(np.degrees(angle)), 2), grid_alignment=round(float(abs(resultant)), 3))
    offset = np.mod(angles[near] - angle, np.pi)
    first = (offset < np.pi / 4) | (offset >= 3 * np.pi / 4)
    directions = [lengths[near][first], lengths[near][~first]]
    result.update(pairs_first_direction=int(len(directions[0])), pairs_second_direction=int(len(directions[1])))
    if min(map(len, directions)) < MIN_PAIRS_PER_DIRECTION:
        return dict(result, reason="grid_not_found")
    first_spacing, second_spacing = (float(np.median(values)) for values in directions)
    result.update(spacing_first_direction=first_spacing, spacing_second_direction=second_spacing)
    if abs(first_spacing / second_spacing - 1) > MAX_DIRECTION_DISAGREEMENT:
        return dict(result, reason="grid_directions_disagree")
    return dict(result, spacing=(first_spacing + second_spacing) / 2)


def bolt_grid_scale(cameras: dict, depth_directory: str | Path, image_directory: str | Path,
                    up: list[float], spacing_m: float, diagonal_spacing_m: float | None = None) -> dict:
    """
    Measure the scale of a reconstruction from the bolt-hole grid seen in its registered frames.

    Args:
        cameras (dict): registered cameras by image name, from read_colmap_cameras.
        depth_directory (str | Path): COLMAP's stereo depth map folder.
        image_directory (str | Path): the undistorted images.
        up (list[float]): the unit up vector in reconstruction coordinates.
        spacing_m (float): the distance between neighbouring bolt holes of a grid with horizontal
            rows, in metres.
        diagonal_spacing_m (float | None): the same for a diagonal grid; None uses spacing_m.

    Returns:
        dict: the record for scene.json; "scale_m_per_unit" is None when no grid was found.
    """
    diagonal_spacing_m = spacing_m if diagonal_spacing_m is None else diagonal_spacing_m
    if not all(np.isfinite(value) and value > 0 for value in (spacing_m, diagonal_spacing_m)):
        raise ValueError("Bolt spacings must be finite and positive")
    up = np.asarray(up, dtype=float)
    lengths, angles, holes, frames = [], [], 0, 0
    for name, camera in sorted(cameras.items()):
        depth_path = colmap_depth_path(depth_directory, name)
        image_path = Path(image_directory) / name
        if not depth_path.is_file() or not image_path.is_file():
            continue
        with Image.open(image_path) as image:
            gray = np.asarray(image.convert("L"), dtype=float)
        pixels = find_bolt_holes(gray)
        points = lift_pixels(pixels, read_colmap_depth(depth_path), camera)
        lifted = np.isfinite(points).all(axis=1)
        holes += int(np.count_nonzero(lifted))
        frames += 1
        # Steps stay within one frame, so small pose errors between frames don't enter.
        frame_lengths, frame_angles = grid_steps(points[lifted], pixels[lifted], up)
        lengths.append(frame_lengths)
        angles.append(frame_angles)
    lattice = lattice_spacing(np.concatenate(lengths or [np.zeros(0)]), np.concatenate(angles or [np.zeros(0)]))
    grid = used = scale = None
    if lattice["spacing"]:
        grid = "diagonal" if abs(lattice["grid_angle_deg"]) > DIAGONAL_GRID_MIN_ANGLE_DEG else "horizontal_rows"
        used = diagonal_spacing_m if grid == "diagonal" else spacing_m
        scale = used / lattice["spacing"]
    return {"status": "calibrated" if scale else "not_found", "source": "bolt_grid",
            "scale_m_per_unit": scale, "grid_type": grid, "spacing_m": used, "frames": frames, "holes": holes,
            **lattice}
