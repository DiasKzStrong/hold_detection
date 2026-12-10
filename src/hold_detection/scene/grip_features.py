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
import multiprocessing
import os

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .extract_holds import NoWallNearby, Params, SceneObject, hold_features, triangle_normals_areas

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
# holds of the yellow and blue wall C routes every incut was negative and most edge depths exceeded
# the protrusion (see docs/extract-holds.md). The planner's defaults made worse betas (a hold that
# opens sideways treated as facing up), so for the demo the user picks routes where these work.
MARK_MEASURED_RELIABLE = True
# Holds are measured in this many forked worker processes at most; each takes about 0.25 s.
MAX_WORKERS = 8
# The flag of a hold with no wall around it to measure against. In practice this is a hold on a
# neighbouring wall in the background of a few close-ups, which COLMAP rebuilds as a small island
# of mesh far from the climbed wall (wall C, job 734f33e2: 56 faces, 2.2 m away). Such a hold is
# not in the frontal photo, so no climber picks it; it keeps its estimates from the masks.
NO_WALL_FLAG = "no_wall_nearby"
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
                               np.random.default_rng([params.seed, index]))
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
