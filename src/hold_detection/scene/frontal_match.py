"""Match holds picked on the frontal photo's 2D analysis to the holds of a 3D analysis.

The frontal photo is analyzed twice: on its own in 2D, where the climber picks the route, and as
one frame of the 3D photo set. Both analyses run SAM 3 on the same photo, so they find nearly the
same hold boxes. The 3D frame is COLMAP's undistorted copy, which is cropped a little, so the
boxes are first aligned with a scale and shift per image axis, fitted on boxes that clearly
correspond. Each 2D hold then takes the frame's box that overlaps it best, and through it the 3D
hold that box belongs to.

Some holds are found in one analysis and not the other, or have no depth in the frontal frame.
For those, the 3D holds are projected into the frontal camera, and a hold whose centre falls
inside the 2D box is taken. On wall C this matched 92 of 119 holds by box and 24 more by
projection.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .route_input import build_planner_input

# Boxes overlapping this much (intersection over union) are trusted to fit the alignment.
MIN_ALIGNMENT_IOU = 0.5
MIN_ALIGNMENT_PAIRS = 4
ALIGNMENT_ROUNDS = 3
# A 2D hold matches a 3D frame box overlapping it at least this much after alignment. Boxes
# of the right frame overlap 0.8-0.9 (median); in other frames, chance overlaps reach about 0.4.
MIN_MATCH_IOU = 0.5


def normalized_box(item: dict) -> list[float] | None:
    """
    Read a hold's or observation's box as fractions of its image.

    Args:
        item (dict): a hold or observation with position_2d_normalized and size_2d_normalized.

    Returns:
        list[float] | None: left, top, right and bottom from 0 to 1, or None without a box.
    """
    center, size = item.get("position_2d_normalized"), item.get("size_2d_normalized")
    if not center or not size:
        return None
    return [center[0] - size[0] / 2, center[1] - size[1] / 2, center[0] + size[0] / 2, center[1] + size[1] / 2]


def box_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """
    Compute the intersection over union of every pair of boxes.

    Args:
        first (np.ndarray): N x 4 boxes as left, top, right, bottom.
        second (np.ndarray): M x 4 boxes.

    Returns:
        np.ndarray: N x M overlaps from 0 to 1.
    """
    left = np.maximum(first[:, None, 0], second[None, :, 0])
    top = np.maximum(first[:, None, 1], second[None, :, 1])
    right = np.minimum(first[:, None, 2], second[None, :, 2])
    bottom = np.minimum(first[:, None, 3], second[None, :, 3])
    intersection = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    area_first = (first[:, 2] - first[:, 0]) * (first[:, 3] - first[:, 1])
    area_second = (second[:, 2] - second[:, 0]) * (second[:, 3] - second[:, 1])
    union = area_first[:, None] + area_second[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def mutual_best_pairs(iou: np.ndarray, minimum: float) -> np.ndarray:
    """
    Find the pairs of boxes that are each other's best match.

    Args:
        iou (np.ndarray): N x M overlaps.
        minimum (float): the smallest overlap a pair may have.

    Returns:
        np.ndarray: K x 2 row and column indices.
    """
    if not iou.size:
        return np.zeros((0, 2), dtype=int)
    rows = np.arange(len(iou))
    best_column = iou.argmax(axis=1)
    mutual = (iou.argmax(axis=0)[best_column] == rows) & (iou[rows, best_column] >= minimum)
    return np.column_stack((rows[mutual], best_column[mutual]))


def move_boxes(boxes: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """
    Scale and shift boxes along each image axis.

    Args:
        boxes (np.ndarray): N x 4 boxes.
        scale (np.ndarray): the x and y scale.
        offset (np.ndarray): the x and y shift.

    Returns:
        np.ndarray: the moved boxes.
    """
    return boxes * np.tile(scale, 2) + np.tile(offset, 2)


def fit_axes(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit target = scale * source + offset along each axis, by least squares on the box edges.

    Args:
        source (np.ndarray): K x 4 boxes.
        target (np.ndarray): K x 4 corresponding boxes.

    Returns:
        tuple[np.ndarray, np.ndarray]: the x and y scale, and the x and y offset.
    """
    scale, offset = np.ones(2), np.zeros(2)
    for axis in (0, 1):
        x = source[:, [axis, axis + 2]].ravel()
        y = target[:, [axis, axis + 2]].ravel()
        scale[axis], offset[axis] = np.polyfit(x, y, 1)
    return scale, offset


def project_holds(holds: list[dict], camera: dict) -> np.ndarray:
    """
    Project 3D holds into a camera's undistorted image.

    Args:
        holds (list[dict]): holds with "position_3d" in reconstruction coordinates.
        camera (dict): the camera, as read by read_colmap_cameras.

    Returns:
        np.ndarray: N x 2 image positions as fractions of the image size; NaN behind the camera.
    """
    points = np.array([hold["position_3d"] for hold in holds], dtype=float).reshape(-1, 3)
    local = points @ np.asarray(camera["rotation"]).T + np.asarray(camera["translation"])
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = np.column_stack((
            (camera["fx"] * local[:, 0] / local[:, 2] + camera["cx"]) / camera["width"],
            (camera["fy"] * local[:, 1] / local[:, 2] + camera["cy"]) / camera["height"]))
    projected[local[:, 2] <= 0] = np.nan
    return projected


def match_frontal_holds(frontal_scene: dict, scene: dict) -> dict:
    """
    Match every hold of the frontal photo's 2D analysis to a 3D hold.

    Args:
        frontal_scene (dict): the 2D scene of the frontal photo.
        scene (dict): the 3D scene, whose "frontal_frame_id" names the frontal photo's frame and
            whose optional "frontal_camera" allows matching by projection.

    Returns:
        dict: "hold_map" (frontal_hold_id, hold_id, method "box" or "projection", and the box
            overlap) per matched hold, "unmatched_frontal_hold_ids", and the "alignment" used.

    Raises:
        ValueError: when the 3D analysis has no registered frontal photo.
    """
    frame_id = scene.get("frontal_frame_id")
    if not frame_id:
        raise ValueError("This 3D analysis has no registered frontal photo, so picked holds can't be found in 3D.")
    holds_by_observation = {observation_id: hold for hold in scene["holds"]
                            for observation_id in hold.get("observation_ids", [])}
    targets = [(observation, holds_by_observation.get(observation["id"])) for observation in scene["observations"]
               if observation.get("frame_id") == frame_id and normalized_box(observation)]
    sources = [hold for hold in frontal_scene["holds"] if normalized_box(hold)]
    source_boxes = np.array([normalized_box(hold) for hold in sources]).reshape(-1, 4)
    target_boxes = np.array([normalized_box(observation) for observation, _ in targets]).reshape(-1, 4)

    scale, offset, pairs = np.ones(2), np.zeros(2), np.zeros((0, 2), dtype=int)
    for _ in range(ALIGNMENT_ROUNDS):
        candidates = mutual_best_pairs(box_iou(move_boxes(source_boxes, scale, offset), target_boxes),
                                       MIN_ALIGNMENT_IOU)
        if len(candidates) < MIN_ALIGNMENT_PAIRS:
            break
        pairs = candidates
        scale, offset = fit_axes(source_boxes[pairs[:, 0]], target_boxes[pairs[:, 1]])

    moved = move_boxes(source_boxes, scale, offset)
    iou = box_iou(moved, target_boxes)
    found, used = {}, set()
    if iou.size:
        for row, column in zip(*linear_sum_assignment(-iou)):
            hold = targets[column][1]
            if iou[row, column] >= MIN_MATCH_IOU and hold is not None and hold.get("position") is not None:
                found[row] = {"frontal_hold_id": sources[row]["id"], "hold_id": hold["id"], "method": "box",
                              "iou": round(float(iou[row, column]), 3)}
                used.add(hold["id"])

    # Projection is trusted only when enough boxes aligned, which shows the photos are the same.
    camera = scene.get("frontal_camera") if len(pairs) >= MIN_ALIGNMENT_PAIRS else None
    candidates = [hold for hold in scene["holds"]
                  if hold.get("position") is not None and hold.get("position_3d") is not None and hold["id"] not in used]
    if camera and candidates:
        projected = project_holds(candidates, camera)
        for row in sorted(set(range(len(sources))) - set(found)):
            left, top, right, bottom = moved[row]
            with np.errstate(invalid="ignore"):
                inside = ((projected[:, 0] >= left) & (projected[:, 0] <= right)
                          & (projected[:, 1] >= top) & (projected[:, 1] <= bottom))
            inside &= np.array([hold["id"] not in used for hold in candidates])
            if inside.any():
                distance = np.hypot(projected[:, 0] - (left + right) / 2, projected[:, 1] - (top + bottom) / 2)
                hold = candidates[int(np.argmin(np.where(inside, distance, np.inf)))]
                found[row] = {"frontal_hold_id": sources[row]["id"], "hold_id": hold["id"],
                              "method": "projection", "iou": None}
                used.add(hold["id"])

    matched = {entry["frontal_hold_id"] for entry in found.values()}
    return {"frame_id": frame_id, "hold_map": [found[row] for row in sorted(found)],
            "unmatched_frontal_hold_ids": [hold["id"] for hold in frontal_scene["holds"] if hold["id"] not in matched],
            "alignment": {"pairs": len(pairs), "scale": scale.round(5).tolist(), "offset": offset.round(5).tolist()}}


def calibration_sources(scene: dict) -> dict:
    """
    Say where a 3D scene's metric scale and up direction came from.

    Args:
        scene (dict): the 3D scene.

    Returns:
        dict: "scale_source" (such as "bolt_grid") and "up_source" (such as "photo_gravity"),
            each None when unknown.
    """
    wall = scene.get("wall") or {}
    reconstruction = wall.get("reconstruction") or {}
    bolt_grid = reconstruction.get("scale_calibration") or {}
    scale_source = None
    if scene.get("units") == "meters":
        if bolt_grid.get("status") == "calibrated":
            scale_source = bolt_grid.get("source")
        else:
            scale_source = "known_length" if reconstruction.get("scale_reference") else "given"
    orientation = wall.get("up_orientation") or {}
    up_source = orientation.get("source") if scene.get("up_axis") == "y" else None
    return {"scale_source": scale_source, "up_source": up_source}


def unique(items: list[str]) -> list[str]:
    """
    Drop repeated items and keep the first occurrence of each.

    Args:
        items (list[str]): the items.

    Returns:
        list[str]: the items without repeats, in order.
    """
    return list(dict.fromkeys(items))


def frontal_planner_input(frontal_scene: dict, scene: dict, hold_ids: list[str], start_hold_ids: list[str],
                          top_hold_id: str) -> dict:
    """
    Build the route planner's input from holds picked on the frontal photo.

    Args:
        frontal_scene (dict): the 2D scene of the frontal photo, whose hold IDs were picked.
        scene (dict): the 3D scene from the photo set that includes the frontal photo.
        hold_ids (list[str]): the picked 2D hold IDs, with the start and finish holds.
        start_hold_ids (list[str]): one or two 2D start hold IDs.
        top_hold_id (str): the 2D finish hold ID.

    Returns:
        dict: "scene" (the planner input, with 3D hold IDs), "hold_map" and
            "unmatched_frontal_hold_ids" for the picked holds, "calibration" and "matching".

    Raises:
        ValueError: when the selection is invalid, a start or finish hold has no 3D match, or the
            3D scene lacks metres or the up direction.
    """
    known = {hold["id"] for hold in frontal_scene["holds"]}
    if len(set(hold_ids)) != len(hold_ids) or len(set(start_hold_ids)) != len(start_hold_ids):
        raise ValueError("Hold IDs and start IDs must each be unique.")
    if missing := set(hold_ids) - known:
        raise ValueError("Unknown frontal hold IDs: " + ", ".join(sorted(missing)))
    if (not 1 <= len(start_hold_ids) <= 2 or not set(start_hold_ids) <= set(hold_ids)
            or top_hold_id not in hold_ids or top_hold_id in start_hold_ids):
        raise ValueError("Choose one or two start holds and a distinct finish from the selection.")
    calibration = calibration_sources(scene)
    if calibration["scale_source"] is None:
        raise ValueError("The 3D scale is unknown: no bolt-hole grid was found in the photos.")
    if calibration["up_source"] is None:
        raise ValueError("The up direction of the 3D wall is unknown.")

    matching = match_frontal_holds(frontal_scene, scene)
    mapping = {entry["frontal_hold_id"]: entry["hold_id"] for entry in matching["hold_map"]}
    if missing := [hold_id for hold_id in [*start_hold_ids, top_hold_id] if hold_id not in mapping]:
        raise ValueError("These start or finish holds were not found in 3D: " + ", ".join(missing)
                         + ". Pick other start or finish holds.")
    starts = unique([mapping[hold_id] for hold_id in start_hold_ids])
    top = mapping[top_hold_id]
    if top in starts:
        raise ValueError("The start and finish holds are the same hold in 3D. Pick other holds.")
    selected = unique([mapping[hold_id] for hold_id in hold_ids if hold_id in mapping])
    route = build_planner_input(scene, selected, starts, top)
    return {"scene": route,
            "hold_map": [entry for entry in matching["hold_map"] if entry["frontal_hold_id"] in hold_ids],
            "unmatched_frontal_hold_ids": [hold_id for hold_id in hold_ids if hold_id not in mapping],
            "calibration": calibration,
            "matching": {"frame_id": matching["frame_id"], **matching["alignment"]}}
