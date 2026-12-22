"""Measure each hold's grip surface on the reconstructed wall mesh with extract_holds' feature code.

extract_holds was written for scans in which every hold had been cut out by hand, in Blender, as
its own mesh object. Here each hold's part of the wall mesh is chosen automatically, in memory: the
mesh faces within HOLD_SURFACE_DISTANCE_M of the points lifted from the hold's masks. The rest of
the mesh is the wall. extract_holds then fits the local wall plane around the hold and measures
the grip surface against it, exactly as for a hand-cut scan.

This needs metres and a known up direction, so it runs only on calibrated 3D scenes.
"""

from concurrent.futures import ProcessPoolExecutor
import gc
import math
import multiprocessing
import os
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .extract_holds import (OPENING_DIRECTIONS, NoWallNearby, Params, SceneObject, hold_features, incut_toward,
                            opening_vector, triangle_normals_areas, wall_frame)

# Mesh faces closer than this to a hold's lifted points belong to the hold.
HOLD_SURFACE_DISTANCE_M = 0.015
# extract_holds was tuned on the Polycam scan of wall C, about 9,100 faces per square metre. Our
# Poisson meshes are about 6 times denser (wall C: 53,500), which makes its RANSAC plane fits 6
# times slower without making them better, so a random share of the wall faces, down to this
# density, takes part in them. Hold faces are never thinned.
WALL_FACES_PER_M2 = 9000
# Measured on the hold's mesh faces; null until measured.
GRIP_FIELDS = ("facing", "grip_area_m2", "slope_deg", "incut_angle_deg", "edge_depth_m", "two_hands",
               "n_faces", "surface_area_m2", "wall_like_area_frac", "plane_inliers")
# Measured from the local wall plane; these replace the estimates from the masks' depth when the
# plane fit worked. Against extract_holds on the Polycam scan of wall C (10 holds of the yellow
# route), the wall angle from the mesh was off by about 3 degrees on average, the one from the
# masks by about 8. Protrusion is not replaced: the masks' estimate was closer (1.7 cm against
# 2.5 cm mean error).
WALL_FIELDS = ("wall_normal", "wall_angle_deg", "wall_kind")
METHOD = "extract_holds_on_reconstructed_mesh"
# A hold measured on the mesh is marked geometry_reliable, so the planner uses its measured facing,
# incut, edge depth and two_hands instead of its defaults. The values are not validated: on the 22
# holds of the yellow and blue wall C routes every incut was negative (now corrected for camera
# tilt, see WALL_C_TILT_FIT) and most edge depths exceeded the protrusion (see docs/extract-holds.md). The planner's defaults made worse betas (a hold that
# opens sideways treated as facing up), so for the demo the user picks routes where these work.
MARK_MEASURED_RELIABLE = True
# Holds are measured in this many forked worker processes at most; each takes about 0.25 s.
MAX_WORKERS = 8
# The flag of a hold with no wall around it to measure against. In practice this is a hold on a
# neighbouring wall in the background of a few close-ups, which COLMAP rebuilds as a small island
# of mesh far from the climbed wall (wall C, job 734f33e2: 56 faces, 2.2 m away). Such a hold is
# not in the frontal photo, so no climber picks it; it keeps its estimates from the masks.
NO_WALL_FLAG = "no_wall_nearby"
# Measured incuts come out far too sloping, because the photos look up at the holds and rarely see
# their tops, so the mesh rounds the tops off. On 3D job bfa5caf1 of wall C, over 197 measured
# holds, incut = -37.3 - 0.0675 * tilt, where tilt is the mean upward tilt of the photos that saw
# the hold, in degrees. The correction takes that trend out, so the average hold is flat:
# corrected = measured - (a + b * tilt), at most INCUT_MAX_DEG. The trend is fitted again on every
# scene with at least TILT_FIT_MIN_HOLDS measured holds; smaller scenes use the wall C fit.
WALL_C_TILT_FIT = (-37.28, -0.0675)
TILT_FIT_MIN_HOLDS = 30
INCUT_MAX_DEG = 30.0
# Opening direction. The grip surface above is the part of a hold that faces up, so every hold
# opens up unless the mesh shows strong evidence of a lip facing right, down or left (see
# choose_opening_directions). The evidence is the hold's steep area facing each way
# (extract_holds.directional_grips). Which way a hold seems to face also follows where the photos
# stood: on the 324 measured holds of wall C (export of 2026-12-21), the left-right asymmetry
# (L - R) / (L + R) = 0.04 + 0.63 * pan, r = 0.51, and the down-up one (D - U) / (D + U) =
# -0.13 + 1.08 * tilt, r = 0.55, where pan and tilt are where the photos stood, from the hold's
# left (+) and from below it (+); see view_offsets. That trend is taken out first, fitted again on
# every scene with at least TILT_FIT_MIN_HOLDS measured holds. A hold then opens toward a
# direction only when, in that direction, its steep area is at least OPENING_MIN_STEEP_AREA_M2
# and OPENING_MIN_AREA_RATIO times its steep area facing up, and its corrected asymmetry is at
# least OPENING_MIN_ASYMMETRY. These thresholds were set on the 9 holds of Blue V5, whose
# directions the climber gave (3 and 4 down, 7 left, the rest up): they find 7 and 4 and miss 3.
# Not validated on other routes. A hold with no grip surface facing up keeps its defaults.
WALL_C_VIEW_FIT = {"left_right": (0.04, 0.63), "down_up": (-0.13, 1.08)}
OPENING_MIN_STEEP_AREA_M2 = 10e-4
OPENING_MIN_AREA_RATIO = 3.0
OPENING_MIN_ASYMMETRY = 0.5
GRIP_SURFACE_FIELDS = ("facing", "slope_deg", "incut_angle_deg", "edge_depth_m", "grip_area_m2")
# The grip surfaces facing right, down and left come out as sloping as the upward ones, for the
# same reason (the mesh rounds off the lips): on wall C (2026-12-21), the mean incut over all
# measured holds was -38 degrees for the surfaces facing up, -41 right, -39 down and -39 left.
# As for the upward surface, the average one is taken to be flat: a hold that opens another way
# than up gets that direction's mean incut over the scene taken out of its incut, at most
# INCUT_MAX_DEG. A scene with fewer than TILT_FIT_MIN_HOLDS surfaces facing that way uses the
# offset of the upward surfaces at zero tilt (the "a" of the incut tilt correction).
#
# Edge depth. The measured edge depth is how far the grip surface's faces reach out from the wall
# plane. The mesh rounds each hold into a blob, so its grip surface reaches from the wall to the
# blob's front, and the depth came out larger than the hold's protrusion on most holds (wall C,
# 2026-12-21: on blue's small 12 x 8 cm crimp 37 mm against 2.2 cm of protrusion, which let the
# planner treat it as a jug). A lip cannot be deeper than the hold sticks out, so the edge depth is
# capped at the hold's protrusion_m (the masks' estimate, the one the scene keeps; see
# apply_grip_features). The cap does not make small depths right, only impossible ones possible.
# The shared inputs of the worker processes, set before they are forked.
_WORK = {}


def hold_samples(hold: dict, observations: dict, transform: np.ndarray) -> np.ndarray | None:
    """
    Collect the points lifted from a hold's masks, in the mesh's metric Y-up frame.

    Args:
        hold (dict): a scene hold.
        observations (dict): scene observations by ID.
        transform (np.ndarray): the 4 x 4 reconstruction-to-GLB transform.

    Returns:
        np.ndarray | None: N x 3 points, or None when no view lifted the hold.
    """
    samples = [observations[observation_id]["geometry"]["samples"] for observation_id in hold["observation_ids"]
               if (observations.get(observation_id) or {}).get("geometry")]
    if not samples:
        return None
    points = np.concatenate([np.asarray(sample, dtype=float).reshape(-1, 3) for sample in samples])
    return points @ transform[:3, :3].T + transform[:3, 3]


def hold_mesh(vertices: np.ndarray, faces: np.ndarray, selected: np.ndarray) -> trimesh.Trimesh:
    """
    Copy some faces of a mesh into a small mesh of their own, without colours, and keep its
    largest connected piece.

    trimesh's submesh copies colour data for the whole mesh into every part, which on a wall of
    a million faces costs tens of megabytes per hold.

    Args:
        vertices (np.ndarray): the wall mesh's vertices.
        faces (np.ndarray): the wall mesh's faces.
        selected (np.ndarray): the indices of the faces to copy.

    Returns:
        trimesh.Trimesh: the part.
    """
    used, inverse = np.unique(faces[selected], return_inverse=True)
    part = trimesh.Trimesh(vertices=vertices[used], faces=inverse.reshape(-1, 3), process=False)
    # Faces near stray lifted points form separate pieces; the hold is the largest piece.
    pieces = trimesh.graph.connected_components(part.face_adjacency, nodes=np.arange(len(part.faces)))
    if len(pieces) > 1:
        largest = max(pieces, key=lambda piece: part.area_faces[piece].sum())
        part = part.submesh([largest], append=True)
    return part


def measure_hold(task: tuple[int, str, bool]) -> tuple[str, dict]:
    """
    Measure one hold with extract_holds' hold_features, using the inputs in _WORK.

    Each hold has its own random generator, so the result doesn't depend on which process
    measures it, or in which order.

    Args:
        task (tuple[int, str, bool]): the hold's index, its ID, and whether the wall's face
            normals are inverted.

    Returns:
        tuple[str, dict | None]: the hold ID and its record, or None when there is no wall around
            the hold to measure it against (see NO_WALL_FLAG).
    """
    index, hold_id, inverted = task
    work = _WORK
    part = hold_mesh(work["vertices"], work["faces"], work["faces_by_hold"][hold_id])
    normals = -work["wall_normals"] if inverted else work["wall_normals"]
    params = work["params"]
    try:
        record = hold_features(SceneObject(hold_id, hold_id, part), work["wall_points"], normals, work["wall_areas"],
                               work["wall_tree"], work["wall_usable"], work["wall_bottom"], work["up"], params,
                               np.random.default_rng([params.seed, index]), directional=True)
    except NoWallNearby:
        return hold_id, None
    return hold_id, record


def measure_all(inverted: bool) -> dict[str, dict]:
    """
    Measure every hold in _WORK, in forked worker processes when there are enough holds.

    Args:
        inverted (bool): whether to invert the wall's face normals.

    Returns:
        dict[str, dict | None]: the records by hold ID; None for a hold with no wall around it.
    """
    tasks = [(index, hold_id, inverted) for index, hold_id in enumerate(_WORK["faces_by_hold"])]
    workers = min(MAX_WORKERS, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1)
    if workers < 2 or len(tasks) < 4 * workers or "fork" not in multiprocessing.get_all_start_methods():
        return dict(map(measure_hold, tasks))
    # Children inherit the inputs without copying. Frozen objects are skipped by the children's
    # garbage collector, which would otherwise touch, and so copy, every object of the scene.
    gc.freeze()
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            return dict(pool.map(measure_hold, tasks, chunksize=8))
    finally:
        gc.unfreeze()


def measure_grip_features(mesh: trimesh.Trimesh, scene: dict, transform: np.ndarray,
                          params: Params | None = None) -> dict[str, dict]:
    """
    Measure every located hold of a scene on the wall mesh.

    Args:
        mesh (trimesh.Trimesh): the wall mesh in the GLB frame: metres, Y up.
        scene (dict): the 3D scene, with observations that keep their lifted samples.
        transform (np.ndarray): the 4 x 4 reconstruction-to-GLB transform.
        params (Params | None): extract_holds' thresholds; None uses its defaults.

    Returns:
        dict[str, dict]: extract_holds' record per hold ID, plus "faces", the number of mesh faces
            chosen for the hold. A hold with no wall around it gets {"skipped": True, "flags":
            [NO_WALL_FLAG], "faces": n} instead of failing the whole scene.
    """
    params = params or Params()
    up = np.array([0.0, 1.0, 0.0])
    observations = {observation["id"]: observation for observation in scene["observations"]}
    centers = np.asarray(mesh.triangles_center)
    tree = cKDTree(centers)
    faces_by_hold = {}
    for hold in scene["holds"]:
        points = hold_samples(hold, observations, transform) if hold.get("position") is not None else None
        if points is None:
            continue
        found = tree.query_ball_point(points, HOLD_SURFACE_DISTANCE_M)
        faces = np.unique(np.concatenate([np.asarray(item, dtype=int) for item in found]))
        if len(faces):
            faces_by_hold[hold["id"]] = faces
    if not faces_by_hold:
        return {}

    normals, areas = triangle_normals_areas(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    covered = np.zeros(len(centers), dtype=bool)
    for faces in faces_by_hold.values():
        covered[faces] = True
    # Like extract_holds, wall faces near any hold don't take part in the wall plane fits.
    distance, _ = cKDTree(centers[covered]).query(centers, distance_upper_bound=params.exclude_margin)
    usable = ~np.isfinite(distance)
    wall_bottom = scene["wall_bottom_height"]
    share = min(1.0, WALL_FACES_PER_M2 * float(areas.sum()) / len(areas))
    wall = np.random.default_rng(params.seed).random(len(areas)) < share
    wall_points, wall_areas, wall_usable = centers[wall], areas[wall], usable[wall]
    _WORK.update(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), faces_by_hold=faces_by_hold,
                 wall_points=wall_points, wall_normals=normals[wall], wall_areas=wall_areas,
                 wall_tree=cKDTree(wall_points), wall_usable=wall_usable, wall_bottom=wall_bottom, up=up, params=params)
    try:
        records = measure_all(inverted=False)
        measured = [record for record in records.values() if record is not None]
        # As in extract_holds: when most holds protrude against the face normals, the winding is inverted.
        if sum("normal_sign_conflict" in record["flags"] for record in measured) > len(measured) / 2:
            records = measure_all(inverted=True)
    finally:
        _WORK.clear()
    for hold_id, record in records.items():
        if record is None:
            records[hold_id] = record = {"skipped": True, "flags": [NO_WALL_FLAG]}
        record["faces"] = int(len(faces_by_hold[hold_id]))
    return records


def apply_grip_features(scene: dict, records: dict[str, dict]) -> None:
    """
    Write measured grip features into the scene's holds.

    Grip fields are always taken from the measurement. The wall normal, angle and kind are taken
    only when the local wall plane was fitted. The mask-based protrusion and footprint are kept.
    extract_holds' flags join the hold's flags. A measured hold is marked geometry_reliable (see
    MARK_MEASURED_RELIABLE). A skipped hold (no wall around it) only gains the flag NO_WALL_FLAG and
    keeps everything else.

    Args:
        scene (dict): the 3D scene, changed in place.
        records (dict[str, dict]): measure_grip_features' records by hold ID.

    Returns:
        None
    """
    if not records:
        return
    for hold in scene["holds"]:
        record = records.get(hold["id"])
        if record is None:
            continue
        if record.get("skipped"):
            # Not measured: the hold keeps its mask estimates and "grip_surface_metrics_unavailable".
            hold["flags"] += [flag for flag in record["flags"] if flag not in hold["flags"]]
            continue
        for key in GRIP_FIELDS:
            hold[key] = record[key]
        if "plane_fit_failed" not in record["flags"]:
            for key in WALL_FIELDS:
                hold[key] = record[key]
        hold["flags"] = [flag for flag in hold["flags"] if flag != "grip_surface_metrics_unavailable"]
        hold["flags"] += [flag for flag in record["flags"] if flag not in hold["flags"] and flag != "no_color"]
        hold["grip_measurement"] = {"method": METHOD, "mesh_faces": record["faces"],
                                    "surface_distance_m": HOLD_SURFACE_DISTANCE_M}
        if MARK_MEASURED_RELIABLE:
            hold["geometry_reliable"] = True
    scene["limitations"] = [item for item in scene.get("limitations", []) if item != "occluded_grip_metrics_unavailable"]
    scene["limitations"].append("grip_metrics_from_reconstructed_mesh_miss_unseen_surfaces")


def camera_tilt_deg(hold: dict, observations: dict, cameras: dict, up: np.ndarray) -> float | None:
    """
    The mean upward tilt of the photos that saw a hold: + = the phone pointed up, - = down.

    Args:
        hold (dict): a scene hold with its observation IDs.
        observations (dict): scene observations by ID, with their source image.
        cameras (dict): COLMAP cameras by image name, with world-to-camera "rotation".
        up (np.ndarray): the unit up direction in reconstruction coordinates.

    Returns:
        float | None: the tilt in degrees, or None when none of the photos has a camera.
    """
    names = {Path(observations[observation_id]["source_image"]).name for observation_id in hold.get("observation_ids", [])
             if (observations.get(observation_id) or {}).get("source_image")}
    tilts = []
    for name in names:
        camera = cameras.get(name)
        if camera is not None:
            # The third row of the world-to-camera rotation is the camera's viewing direction.
            forward = np.asarray(camera["rotation"], dtype=float)[2]
            tilts.append(math.degrees(math.asin(float(np.clip(forward @ up, -1.0, 1.0)))))
    return float(np.mean(tilts)) if tilts else None


def set_incut(hold: dict, incut_deg: float) -> bool:
    """
    Turn a hold's facing up or down so that its incut becomes incut_deg, keeping how far it opens
    sideways along the wall, and update slope_deg to match.

    Args:
        hold (dict): a scene hold with "facing" and "wall_normal" in the Y-up frame, changed in place.
        incut_deg (float): the new incut: + = toward the wall, - = sloping away from it.

    Returns:
        bool: False when the wall has no horizontal direction (a flat roof), and nothing changed.
    """
    facing = np.asarray(hold["facing"], dtype=float)
    out = np.asarray(hold["wall_normal"], dtype=float) * [1.0, 0.0, 1.0]
    if np.linalg.norm(out) < 1e-6:
        return False
    out /= np.linalg.norm(out)
    up_part, out_part = facing[1], float(facing @ out)
    side = facing - out_part * out - up_part * np.array([0.0, 1.0, 0.0])
    radius = math.hypot(up_part, out_part)
    angle = math.radians(incut_deg)
    new = side + radius * math.cos(angle) * np.array([0.0, 1.0, 0.0]) - radius * math.sin(angle) * out
    new /= np.linalg.norm(new)
    hold["facing"] = [round(float(x), 5) for x in new]
    hold["incut_angle_deg"] = round(float(incut_deg), 2)
    hold["slope_deg"] = round(math.degrees(math.acos(float(np.clip(new[1], -1.0, 1.0)))), 2)
    return True


def correct_incut_for_camera_tilt(scene: dict, cameras: dict, up: list[float] | np.ndarray) -> dict:
    """
    Take the camera-tilt trend out of every measured incut (see WALL_C_TILT_FIT).

    Each corrected hold keeps its measured incut and its photos' tilt in "grip_measurement".

    Args:
        scene (dict): the 3D scene after apply_grip_features, changed in place.
        cameras (dict): COLMAP cameras by image name, with world-to-camera "rotation".
        up (list[float] | np.ndarray): the up direction in reconstruction coordinates.

    Returns:
        dict: the trend removed: "a_deg", "b" (degrees of incut per degree of tilt), "holds" (how
            many holds it was fitted on) and "source" ("this_scene" or "wall_c_default"); also
            stored as scene["incut_tilt_correction"].
    """
    up = np.asarray(up, dtype=float)
    up /= np.linalg.norm(up)
    observations = {observation["id"]: observation for observation in scene["observations"]}
    tilts = {hold["id"]: camera_tilt_deg(hold, observations, cameras, up) for hold in scene["holds"]}
    measured = [hold for hold in scene["holds"]
                if hold.get("incut_angle_deg") is not None and tilts[hold["id"]] is not None]
    if len(measured) >= TILT_FIT_MIN_HOLDS:
        b, a = np.polyfit([tilts[hold["id"]] for hold in measured], [hold["incut_angle_deg"] for hold in measured], 1)
        source = "this_scene"
    else:
        a, b = WALL_C_TILT_FIT
        source = "wall_c_default"
    for hold in measured:
        if hold.get("facing") is None or hold.get("wall_normal") is None:
            continue
        incut, tilt = hold["incut_angle_deg"], tilts[hold["id"]]
        if set_incut(hold, min(INCUT_MAX_DEG, incut - (a + b * tilt))):
            hold.setdefault("grip_measurement", {}).update(measured_incut_angle_deg=incut,
                                                         camera_tilt_deg=round(tilt, 2))
    correction = {"a_deg": round(float(a), 3), "b": round(float(b), 4), "holds": len(measured), "source": source}
    scene["incut_tilt_correction"] = correction
    return correction


def view_offsets(hold: dict, observations: dict, cameras: dict, transform: np.ndarray) -> tuple[float, float] | None:
    """
    Where the photos that saw a hold stood, relative to it, in its wall frame.

    Args:
        hold (dict): a scene hold with "position" and "wall_normal" in the GLB frame (Y up).
        observations (dict): scene observations by ID, with their source image.
        cameras (dict): COLMAP cameras by image name, with world-to-camera "rotation" and
            "translation" in reconstruction coordinates.
        transform (np.ndarray): the 4 x 4 reconstruction-to-GLB transform.

    Returns:
        tuple[float, float] | None: (pan, tilt), the mean over the photos of the unit vector from
            the camera to the hold, along the wall to the climber's right and up the wall: pan > 0
            = photos from the hold's left, tilt > 0 = from below it. None when no photo has a camera.
    """
    up = np.array([0.0, 1.0, 0.0])
    horizontal, along = wall_frame(np.asarray(hold["wall_normal"], dtype=float), up)
    position = np.asarray(hold["position"], dtype=float)
    names = {Path(observations[observation_id]["source_image"]).name for observation_id in hold.get("observation_ids", [])
             if (observations.get(observation_id) or {}).get("source_image")}
    views = []
    for name in names:
        camera = cameras.get(name)
        if camera is None or "translation" not in camera:
            continue
        rotation, translation = np.asarray(camera["rotation"], dtype=float), np.asarray(camera["translation"], dtype=float)
        centre = transform[:3, :3] @ (-rotation.T @ translation) + transform[:3, 3]
        view = position - centre
        if np.linalg.norm(view) > 1e-9:
            views.append(view / np.linalg.norm(view))
    if not views:
        return None
    mean = np.mean(views, axis=0)
    return float(mean @ horizontal), float(mean @ along)


def turn_incut(facing: np.ndarray, normal: np.ndarray, toward: np.ndarray, up: np.ndarray, incut_deg: float) -> np.ndarray:
    """
    Turn a facing toward or away from the wall so that its incut toward a direction becomes
    incut_deg, keeping its part across that direction. For "up" this is what set_incut does.

    Args:
        facing (np.ndarray): unit grip-surface normal (3,).
        normal (np.ndarray): unit wall normal into the room (3,).
        toward (np.ndarray): unit opening direction, from opening_vector (3,).
        up (np.ndarray): unit up vector (3,).
        incut_deg (float): the new incut: + = toward the wall, - = sloping away from it.

    Returns:
        np.ndarray: the new unit facing (3,).
    """
    out = normal - (normal @ toward) * toward
    out = out / np.linalg.norm(out) if np.linalg.norm(out) > 1e-6 else -wall_frame(normal, up)[1]
    along, out_part = float(facing @ toward), float(facing @ out)
    across = facing - along * toward - out_part * out
    radius = math.hypot(along, out_part)
    angle = math.radians(incut_deg)
    new = across + radius * math.cos(angle) * toward - radius * math.sin(angle) * out
    return new / np.linalg.norm(new)


def asymmetry(a: float, b: float) -> float | None:
    """
    (a - b) / (a + b): +1 when only a, -1 when only b.

    Args:
        a (float): one area.
        b (float): the opposite area.

    Returns:
        float | None: the asymmetry, or None when both are zero.
    """
    return (a - b) / (a + b) if a + b > 0 else None


def choose_opening_directions(scene: dict, records: dict[str, dict], cameras: dict, transform: np.ndarray) -> dict:
    """
    Decide which way each measured hold opens, and measure the grip surface that way.

    A hold opens up unless the mesh shows strong evidence of a lip facing right, down or left
    (see OPENING_MIN_ASYMMETRY and the comment above it); a direction a person gave in the
    scene's annotations ("opening_direction" up, right, down or left) is used as given. A hold
    that opens another way than up gets that direction's facing, slope, incut (toward that
    direction, with the scene's mean incut of the surfaces facing that way taken out; see the
    comment above), edge depth and grip area in place of the upward ones, which are kept in
    grip_measurement["up_surface"]; its "opening_direction" is set. A hold that opens up is not
    changed.
    Every measured hold gets the evidence in grip_measurement["opening_direction"].

    Run it after correct_incut_for_camera_tilt, which applies to upward grip surfaces only.

    Args:
        scene (dict): the 3D scene after apply_grip_features, changed in place.
        records (dict[str, dict]): measure_grip_features' records by hold ID.
        cameras (dict): COLMAP cameras by image name, with world-to-camera "rotation" and "translation".
        transform (np.ndarray): the 4 x 4 reconstruction-to-GLB transform.

    Returns:
        dict: the camera trend removed and the thresholds, also stored as
            scene["opening_direction_fit"], with the number of holds opening each way.
    """
    up = np.array([0.0, 1.0, 0.0])
    observations = {observation["id"]: observation for observation in scene["observations"]}
    rows = []
    for hold in scene["holds"]:
        record = records.get(hold["id"])
        if record is None or record.get("skipped") or "directional" not in record or hold.get("wall_normal") is None:
            continue
        rows.append((hold, record, record["directional"]["steep_area_m2"],
                     view_offsets(hold, observations, cameras, transform)))
    samples = {"left_right": [], "down_up": []}
    for _, _, area, view in rows:
        if view is None:
            continue
        left_right, down_up = asymmetry(area["left"], area["right"]), asymmetry(area["down"], area["up"])
        if left_right is not None:
            samples["left_right"].append((view[0], left_right))
        if down_up is not None:
            samples["down_up"].append((view[1], down_up))
    fit, source = {}, {}
    for key, pairs in samples.items():
        if len(pairs) >= TILT_FIT_MIN_HOLDS:
            b, a = np.polyfit(*np.asarray(pairs).T, 1)
            fit[key], source[key] = (float(a), float(b)), "this_scene"
        else:
            fit[key], source[key] = WALL_C_VIEW_FIT[key], "wall_c_default"
    # The incut offset of the grip surfaces facing each way other than up.
    tilt_fit = scene.get("incut_tilt_correction") or {}
    up_offset = tilt_fit.get("a_deg", WALL_C_TILT_FIT[0])
    offsets = {}
    for direction in OPENING_DIRECTIONS[1:]:
        incuts = [grip["incut_angle_deg"] for _, record, _, _ in rows
                  if (grip := record["directional"]["grips"].get(direction)) is not None]
        offsets[direction] = ((float(np.mean(incuts)), "this_scene", len(incuts)) if len(incuts) >= TILT_FIT_MIN_HOLDS
                              else (float(up_offset), "upward_surfaces", len(incuts)))
    counts = dict.fromkeys(OPENING_DIRECTIONS, 0)
    for hold, record, area, view in rows:
        corrected = {}
        if view is not None:
            left_right, down_up = asymmetry(area["left"], area["right"]), asymmetry(area["down"], area["up"])
            if left_right is not None:
                a, b = fit["left_right"]
                corrected["left"] = left_right - (a + b * view[0])
                corrected["right"] = -corrected["left"]
            if down_up is not None:
                a, b = fit["down_up"]
                corrected["down"] = down_up - (a + b * view[1])
        given = hold.get("opening_direction")
        if given in OPENING_DIRECTIONS:
            direction, how = given, "human"
        else:
            direction, how = "up", "assumed_up"
            if record.get("facing") is not None:
                strong = [d for d, score in corrected.items()
                          if score >= OPENING_MIN_ASYMMETRY and area[d] >= OPENING_MIN_STEEP_AREA_M2
                          and area[d] >= OPENING_MIN_AREA_RATIO * area["up"]]
                if strong:
                    direction, how = max(strong, key=corrected.get), "mesh_evidence"
        grip = record["directional"]["grips"].get(direction) if direction != "up" else None
        measurement = hold.setdefault("grip_measurement", {})
        if direction != "up" and grip is None:
            # A person said so, but the mesh has no surface facing that way: nothing to measure.
            if "no_grip_surface_in_opening_direction" not in hold["flags"]:
                hold["flags"].append("no_grip_surface_in_opening_direction")
            for key in GRIP_SURFACE_FIELDS:
                hold[key] = None
        elif direction != "up":
            measurement["up_surface"] = {key: hold.get(key) for key in GRIP_SURFACE_FIELDS}
            for key in ("measured_incut_angle_deg", "camera_tilt_deg"):
                if key in measurement:
                    measurement["up_surface"][key] = measurement.pop(key)
            for key in GRIP_SURFACE_FIELDS:
                hold[key] = grip[key]
            # The incut is measured against the hold's wall normal, which may be the masks' estimate.
            normal = np.asarray(hold["wall_normal"], dtype=float)
            toward = opening_vector(direction, normal, up)
            facing = np.asarray(grip["facing"], dtype=float)
            measured = incut_toward(facing, normal, toward, up)
            incut = min(INCUT_MAX_DEG, measured - offsets[direction][0])
            facing = turn_incut(facing, normal, toward, up, incut)
            hold["facing"] = [round(float(x), 5) for x in facing]
            hold["incut_angle_deg"] = round(incut, 2)
            hold["slope_deg"] = round(math.degrees(math.acos(float(np.clip(facing @ up, -1.0, 1.0)))), 2)
            measurement["measured_incut_angle_deg"] = round(measured, 2)
        if direction != "up":
            hold["opening_direction"] = direction
        counts[direction] += 1
        measurement["opening_direction"] = {
            "direction": direction, "source": how,
            "steep_area_cm2": {d: round(area[d] * 1e4, 2) for d in OPENING_DIRECTIONS},
            "camera_corrected_asymmetry": {d: round(score, 3) for d, score in corrected.items()},
            "photos_from": None if view is None else {"pan": round(view[0], 3), "tilt": round(view[1], 3)},
        }
    result = {"left_right": {"a": round(fit["left_right"][0], 4), "b": round(fit["left_right"][1], 4),
                             "holds": len(samples["left_right"]), "source": source["left_right"]},
              "down_up": {"a": round(fit["down_up"][0], 4), "b": round(fit["down_up"][1], 4),
                          "holds": len(samples["down_up"]), "source": source["down_up"]},
              "min_steep_area_m2": OPENING_MIN_STEEP_AREA_M2, "min_area_ratio": OPENING_MIN_AREA_RATIO,
              "min_asymmetry": OPENING_MIN_ASYMMETRY, "holds_by_direction": counts,
              "incut_offset_deg": {d: {"a_deg": round(offset, 3), "source": how, "surfaces": n}
                                   for d, (offset, how, n) in offsets.items()}}
    scene["opening_direction_fit"] = result
    return result


def cap_edge_depth_at_protrusion(scene: dict) -> dict:
    """
    Cap every measured edge depth at the hold's protrusion (see the comment on edge depth above).

    A capped hold keeps its measured depth in grip_measurement["measured_edge_depth_m"]. Run it
    after choose_opening_directions, so that it applies to the depth in the hold's opening direction.

    Args:
        scene (dict): the 3D scene after the grip features, changed in place.

    Returns:
        dict: "holds" (measured holds with an edge depth and a protrusion) and "capped" (how many
            were deeper than their protrusion); also stored as scene["edge_depth_cap"].
    """
    holds = capped = 0
    for hold in scene["holds"]:
        depth, protrusion = hold.get("edge_depth_m"), hold.get("protrusion_m")
        if "grip_measurement" not in hold or depth is None or protrusion is None:
            continue
        holds += 1
        if depth > protrusion:
            capped += 1
            hold["grip_measurement"]["measured_edge_depth_m"] = depth
            hold["edge_depth_m"] = round(float(protrusion), 4)
    result = {"method": "edge_depth_at_most_protrusion", "holds": holds, "capped": capped}
    scene["edge_depth_cap"] = result
    return result
