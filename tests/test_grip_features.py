"""Grip features are measured on the reconstructed wall mesh with extract_holds' feature code."""

import numpy as np
import pytest
import trimesh

from hold_detection.reconstruction.colmap import ply_vertex_count
from hold_detection.scene.extract_holds import incut_toward, opening_vector
from hold_detection.scene.grip_features import (INCUT_MAX_DEG, WALL_C_TILT_FIT, apply_grip_features,
                                                choose_opening_directions, correct_incut_for_camera_tilt,
                                                cap_edge_depth_at_protrusion, measure_grip_features, set_incut,
                                                turn_incut)


def wall_with_hold() -> trimesh.Trimesh:
    """
    Build a 1 m vertical wall facing +z with a 10 x 6 x 4 cm box hold on it, Y up.

    Returns:
        trimesh.Trimesh: the wall and the hold in one mesh.
    """
    steps = np.linspace(0, 1, 101)
    x, y = np.meshgrid(steps, steps, indexing="ij")
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    index = np.arange(x.size).reshape(x.shape)
    corner = index[:-1, :-1].ravel()
    right, up, both = index[1:, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((corner, right, both)), np.column_stack((corner, both, up))))
    wall = trimesh.Trimesh(vertices, faces, process=False)
    hold = trimesh.creation.box(extents=(0.1, 0.06, 0.04)).subdivide().subdivide()
    hold.apply_translation((0.5, 0.5, 0.02))
    return trimesh.util.concatenate([wall, hold])


def test_grip_features_come_from_the_hold_faces_near_its_lifted_points():
    # Lifted points on the hold's front face and its top, the grip surface.
    grid = np.linspace(0.1, 0.9, 9)
    front = [(0.45 + 0.1 * u, 0.47 + 0.06 * v, 0.04) for u in grid for v in grid]
    top = [(0.45 + 0.1 * u, 0.53, 0.04 * v) for u in grid for v in grid]
    scene = {
        "wall_bottom_height": 0.0,
        "limitations": ["occluded_grip_metrics_unavailable"],
        "holds": [{"id": "h", "position": [0.5, 0.5, 0.04], "observation_ids": ["o"], "protrusion_m": 0.03,
                   "wall_normal": [0.0, 0.3, 0.95], "wall_angle_deg": 17.0, "wall_kind": "slab",
                   "flags": ["grip_surface_metrics_unavailable"]},
                  {"id": "unmapped", "position": None, "observation_ids": [], "flags": []}],
        "observations": [{"id": "o", "geometry": {"samples": front + top}}],
    }
    records = measure_grip_features(wall_with_hold(), scene, np.eye(4))
    assert list(records) == ["h"]
    record = records["h"]
    assert record["wall_normal"] == pytest.approx([0, 0, 1], abs=1e-3)
    assert record["wall_kind"] == "vertical"
    assert record["protrusion_m"] == pytest.approx(0.04, abs=1e-3)
    assert record["grip_area_m2"] == pytest.approx(0.1 * 0.04, rel=0.05)
    assert record["slope_deg"] == pytest.approx(0, abs=1)
    assert record["edge_depth_m"] == pytest.approx(0.04, abs=2e-3)

    apply_grip_features(scene, records)
    hold = scene["holds"][0]
    assert hold["wall_angle_deg"] == pytest.approx(0, abs=0.1) and hold["slope_deg"] == record["slope_deg"]
    assert hold["protrusion_m"] == 0.03, "the protrusion from the masks is kept"
    assert "grip_surface_metrics_unavailable" not in hold["flags"] and "no_color" not in hold["flags"]
    assert hold["grip_measurement"]["mesh_faces"] == record["faces"]
    assert hold["geometry_reliable"], "the planner uses measured grip values only from reliable holds"
    assert scene["limitations"] == ["grip_metrics_from_reconstructed_mesh_miss_unseen_surfaces"]
    assert scene["holds"][1] == {"id": "unmapped", "position": None, "observation_ids": [], "flags": []}


def test_ply_vertex_count_reads_the_header(tmp_path):
    path = tmp_path / "fused.ply"
    path.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 487675\nproperty float x\nend_header\n\x00\x01")
    assert ply_vertex_count(path) == 487675
    path.write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
    assert ply_vertex_count(path) == 0


def test_a_hold_with_no_wall_around_it_is_skipped_and_the_others_are_measured():
    # A small box 3 m to the side of the wall, alone: a hold on a background wall that COLMAP
    # rebuilt as an island of mesh without its wall (blue wall C job 734f33e2).
    island = trimesh.creation.box(extents=(0.05, 0.05, 0.05)).subdivide()
    island.apply_translation((4.0, 0.5, 0.5))
    mesh = trimesh.util.concatenate([wall_with_hold(), island])
    grid = np.linspace(0.1, 0.9, 9)
    on_wall = [(0.45 + 0.1 * u, 0.47 + 0.06 * v, 0.04) for u in grid for v in grid]
    # The island is all hold: points were lifted on every side of it.
    on_island = island.triangles_center.tolist()
    estimates = {"protrusion_m": 0.03, "wall_angle_deg": 17.0, "geometry_reliable": False,
                 "flags": ["grip_surface_metrics_unavailable"]}
    scene = {
        "wall_bottom_height": 0.0,
        "limitations": [],
        "holds": [{"id": "h", "position": [0.5, 0.5, 0.04], "observation_ids": ["o"], **estimates},
                  {"id": "island", "position": [4.0, 0.5, 0.5], "observation_ids": ["p"],
                   **estimates, "flags": list(estimates["flags"])}],
        "observations": [{"id": "o", "geometry": {"samples": on_wall}},
                         {"id": "p", "geometry": {"samples": on_island}}],
    }
    records = measure_grip_features(mesh, scene, np.eye(4))
    assert records["island"]["skipped"] and records["island"]["flags"] == ["no_wall_nearby"]
    assert records["island"]["faces"] > 0
    assert records["h"]["wall_normal"] == pytest.approx([0, 0, 1], abs=1e-3)

    apply_grip_features(scene, records)
    hold, island_hold = scene["holds"]
    assert "grip_measurement" in hold and hold["wall_angle_deg"] == pytest.approx(0, abs=0.1)
    assert island_hold["flags"] == ["grip_surface_metrics_unavailable", "no_wall_nearby"]
    assert island_hold["wall_angle_deg"] == 17.0 and "grip_measurement" not in island_hold
    assert hold["geometry_reliable"] and not island_hold["geometry_reliable"]


def tilted_scene(tilts_deg: list[float], incuts_deg: list[float]) -> tuple[dict, dict]:
    """
    Build a scene of holds on a vertical wall facing +z, Y up, each seen by one photo tilted
    upward by the given angle, with the given measured incut.

    Args:
        tilts_deg (list[float]): each hold's photo tilt, + = pointing up.
        incuts_deg (list[float]): each hold's measured incut.

    Returns:
        tuple[dict, dict]: the scene and the COLMAP cameras by image name.
    """
    scene = {"holds": [], "observations": []}
    cameras = {}
    for index, (tilt, incut) in enumerate(zip(tilts_deg, incuts_deg)):
        t, i = np.radians(tilt), np.radians(incut)
        # Rotation about x: the third row, the viewing direction, points up by the tilt.
        cameras[f"frame_{index:05d}.jpg"] = {"rotation": [[1, 0, 0], [0, np.cos(t), -np.sin(t)],
                                                          [0, np.sin(t), np.cos(t)]]}
        scene["observations"].append({"id": f"o{index}", "source_image": f"/runs/x/frame_{index:05d}.jpg"})
        scene["holds"].append({"id": f"h{index}", "observation_ids": [f"o{index}"], "wall_normal": [0.0, 0.0, 1.0],
                               "facing": [0.0, float(np.cos(i)), float(-np.sin(i))], "incut_angle_deg": incut,
                               "slope_deg": abs(incut), "grip_measurement": {"method": "test"}})
    return scene, cameras


def test_the_camera_tilt_trend_is_taken_out_of_measured_incuts():
    # Every hold measures 37 degrees too sloping, a little more for photos tilted further up.
    tilts = list(np.linspace(-5, 35, 40))
    scene, cameras = tilted_scene(tilts, [-37.0 - 0.07 * tilt for tilt in tilts])
    correction = correct_incut_for_camera_tilt(scene, cameras, [0.0, 1.0, 0.0])
    assert correction["source"] == "this_scene" and correction["holds"] == 40
    assert correction["a_deg"] == pytest.approx(-37.0, abs=1e-3) and correction["b"] == pytest.approx(-0.07, abs=1e-4)
    for hold, tilt in zip(scene["holds"], tilts):
        assert hold["incut_angle_deg"] == pytest.approx(0.0, abs=0.01)
        assert hold["facing"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-4)
        assert hold["slope_deg"] == pytest.approx(0.0, abs=0.01)
        assert hold["grip_measurement"]["measured_incut_angle_deg"] == pytest.approx(-37.0 - 0.07 * tilt)
        assert hold["grip_measurement"]["camera_tilt_deg"] == pytest.approx(tilt, abs=0.01)
    assert scene["incut_tilt_correction"] == correction


def test_a_small_scene_uses_the_wall_c_fit_and_incut_is_capped():
    scene, cameras = tilted_scene([0.0, 10.0], [20.0, -40.0])
    # The second hold also opens a little sideways, toward +x.
    facing = np.array([0.3, np.cos(np.radians(-40.0)), -np.sin(np.radians(-40.0))])
    scene["holds"][1]["facing"] = (facing / np.linalg.norm(facing)).tolist()
    scene["holds"].append({"id": "unseen", "observation_ids": [], "wall_normal": [0, 0, 1],
                           "facing": [0, 1, 0], "incut_angle_deg": -40.0})
    correction = correct_incut_for_camera_tilt(scene, cameras, [0.0, 1.0, 0.0])
    a, b = WALL_C_TILT_FIT
    assert correction["source"] == "wall_c_default" and correction["holds"] == 2
    capped, sloping, unseen = scene["holds"]
    assert capped["incut_angle_deg"] == INCUT_MAX_DEG
    assert sloping["incut_angle_deg"] == pytest.approx(-40.0 - (a + b * 10.0), abs=0.01)
    # Only the up-and-out part turns: the sideways part stays as it was.
    assert sloping["facing"][0] == pytest.approx(0.3 / np.linalg.norm(facing), abs=1e-4)
    assert unseen["incut_angle_deg"] == -40.0 and "grip_measurement" not in unseen


def wall_with_sidepull() -> tuple[trimesh.Trimesh, list]:
    """
    Build a 1 m vertical wall facing +z with a sidepull on it, Y up: a 20 cm tall wedge whose
    4 cm deep vertical face opens to the climber's left (-x) and whose other side ramps down to
    the wall over 10 cm.

    Returns:
        tuple[trimesh.Trimesh, list]: the mesh, and points on the sidepull's face and ramp, as if
            lifted from its masks.
    """
    wall = wall_with_hold().split(only_watertight=False)
    wall = max(wall, key=lambda part: part.area)
    corners = [(x, y, z) for y in (0.4, 0.6) for x, z in ((0.45, 0.0), (0.45, 0.04), (0.55, 0.0))]
    wedge = trimesh.convex.convex_hull(np.array(corners)).subdivide().subdivide().subdivide()
    grid = np.linspace(0.05, 0.95, 10)
    face = [(0.45, 0.4 + 0.2 * v, 0.04 * u) for u in grid for v in grid]
    ramp = [(0.45 + 0.1 * u, 0.4 + 0.2 * v, 0.04 * (1 - u)) for u in grid for v in grid]
    return trimesh.util.concatenate([wall, wedge]), face + ramp


def front_camera() -> dict:
    """
    One COLMAP camera 2 m in front of the wall's middle, looking straight at it.

    Returns:
        dict: the camera by image name, with world-to-camera rotation and translation.
    """
    rotation = np.diag([1.0, -1.0, -1.0])  # the third row, the viewing direction, is -z
    centre = np.array([0.5, 0.5, 2.0])
    return {"frame_00000.jpg": {"rotation": rotation.tolist(), "translation": (-rotation @ centre).tolist()}}


def one_hold_scene(samples: list, position: list, **hold) -> dict:
    """
    A scene with one hold, seen by front_camera's photo.

    Args:
        samples (list): the points lifted from the hold's masks.
        position (list): the hold's position.
        **hold: more hold fields, e.g. a human opening_direction.

    Returns:
        dict: the scene.
    """
    return {"wall_bottom_height": 0.0, "limitations": [],
            "holds": [{"id": "h", "position": position, "observation_ids": ["o"], "protrusion_m": 0.04,
                       "flags": [], **hold}],
            "observations": [{"id": "o", "source_image": "/runs/x/frame_00000.jpg",
                              "geometry": {"samples": samples}}]}


def test_incut_toward_up_is_extract_holds_incut_and_sideways_is_measured_toward_the_side():
    up, normal = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.26, 0.97]) / np.linalg.norm([0.0, 0.26, 0.97])
    facing = np.array([0.1, 0.9, -0.3]) / np.linalg.norm([0.1, 0.9, -0.3])
    out = normal * [1, 0, 1] / np.linalg.norm(normal * [1, 0, 1])
    expected = np.degrees(np.arctan2(-facing @ out, facing @ up))
    assert incut_toward(facing, normal, opening_vector("up", normal, up), up) == pytest.approx(expected)
    vertical = np.array([0.0, 0.0, 1.0])
    assert opening_vector("right", vertical, up) == pytest.approx([1, 0, 0])
    assert opening_vector("left", vertical, up) == pytest.approx([-1, 0, 0])
    # A lip facing left and turned 10 degrees back toward the wall is 10 degrees incut.
    turned = np.array([-np.cos(np.radians(10)), 0.0, -np.sin(np.radians(10))])
    assert incut_toward(turned, vertical, opening_vector("left", vertical, up), up) == pytest.approx(10.0)
    # Turning a facing to a new incut: upward, the same as set_incut; sideways, the incut it asks for.
    hold = {"facing": facing.tolist(), "wall_normal": normal.tolist()}
    set_incut(hold, 12.0)
    assert turn_incut(facing, normal, up, up, 12.0) == pytest.approx(hold["facing"], abs=1e-5)
    left = opening_vector("left", vertical, up)
    assert incut_toward(turn_incut(turned, vertical, left, up, -5.0), vertical, left, up) == pytest.approx(-5.0)


def test_a_hold_opens_sideways_only_on_strong_evidence_from_the_mesh():
    mesh, samples = wall_with_sidepull()
    scene = one_hold_scene(samples, [0.47, 0.5, 0.02])
    records = measure_grip_features(mesh, scene, np.eye(4))
    steep = records["h"]["directional"]["steep_area_m2"]
    assert steep["left"] == pytest.approx(0.2 * 0.04, rel=0.05) and steep["right"] == pytest.approx(0, abs=1e-5)
    # Only the parts of the end caps near the lifted points belong to the hold.
    assert 0 < steep["up"] < steep["left"] / 3 and steep["down"] == pytest.approx(steep["up"], rel=0.05)
    apply_grip_features(scene, records)
    correct_incut_for_camera_tilt(scene, {}, [0.0, 1.0, 0.0])
    upward = {key: scene["holds"][0][key] for key in ("facing", "incut_angle_deg", "edge_depth_m")}
    fit = choose_opening_directions(scene, records, front_camera(), np.eye(4))
    assert fit["left_right"]["source"] == "wall_c_default" and fit["holds_by_direction"]["left"] == 1
    hold = scene["holds"][0]
    assert hold["opening_direction"] == "left"
    # The face is flat, but like every left-facing surface it gets the mean scene offset taken
    # out; with one hold that is the upward surfaces' (-37 degrees), so it ends at the cap.
    assert fit["incut_offset_deg"]["left"]["source"] == "upward_surfaces"
    assert hold["grip_measurement"]["measured_incut_angle_deg"] == pytest.approx(0, abs=1)
    assert hold["incut_angle_deg"] == INCUT_MAX_DEG and hold["slope_deg"] == pytest.approx(90, abs=1)
    turned = np.radians(INCUT_MAX_DEG)
    assert hold["facing"] == pytest.approx([-np.cos(turned), 0, -np.sin(turned)], abs=0.02)
    assert hold["edge_depth_m"] == pytest.approx(0.04, abs=2e-3)
    evidence = hold["grip_measurement"]["opening_direction"]
    assert evidence["source"] == "mesh_evidence" and evidence["photos_from"] == pytest.approx({"pan": 0, "tilt": 0}, abs=0.02)
    assert {key: hold["grip_measurement"]["up_surface"][key] for key in upward} == upward


def test_a_box_hold_opens_up_and_a_person_can_say_otherwise():
    grid = np.linspace(0.1, 0.9, 9)
    samples = [(0.45 + 0.1 * u, 0.47 + 0.06 * v, 0.04) for u in grid for v in grid]
    for given in (None, "down"):
        scene = one_hold_scene(samples, [0.5, 0.5, 0.04], **({"opening_direction": given} if given else {}))
        records = measure_grip_features(wall_with_hold(), scene, np.eye(4))
        apply_grip_features(scene, records)
        before = dict(scene["holds"][0])
        choose_opening_directions(scene, records, front_camera(), np.eye(4))
        hold = scene["holds"][0]
        evidence = hold["grip_measurement"].pop("opening_direction")
        if given is None:
            # Four sides of equal steepness: no evidence, so the box opens up and nothing changes.
            assert evidence["source"] == "assumed_up" and hold == before and "opening_direction" not in hold
        else:
            assert evidence["source"] == "human" and hold["opening_direction"] == "down"
            turned = np.radians(INCUT_MAX_DEG)
            assert hold["grip_measurement"]["measured_incut_angle_deg"] == pytest.approx(0, abs=1)
            assert hold["facing"] == pytest.approx([0, -np.cos(turned), -np.sin(turned)], abs=0.02)
            assert hold["slope_deg"] == pytest.approx(180 - INCUT_MAX_DEG, abs=1)
            assert hold["grip_measurement"]["up_surface"]["facing"] == pytest.approx([0, 1, 0], abs=0.02)


def test_edge_depth_is_capped_at_the_protrusion():
    # The 4 cm box measures 4 cm of edge depth; the masks say it sticks out 3 cm.
    grid = np.linspace(0.1, 0.9, 9)
    samples = ([(0.45 + 0.1 * u, 0.47 + 0.06 * v, 0.04) for u in grid for v in grid]
               + [(0.45 + 0.1 * u, 0.53, 0.04 * v) for u in grid for v in grid])
    scene = one_hold_scene(samples, [0.5, 0.5, 0.04])
    scene["holds"][0]["protrusion_m"] = 0.03
    scene["holds"].append({"id": "unmeasured", "edge_depth_m": None, "protrusion_m": 0.02, "flags": []})
    apply_grip_features(scene, measure_grip_features(wall_with_hold(), scene, np.eye(4)))
    assert scene["holds"][0]["edge_depth_m"] == pytest.approx(0.04, abs=2e-3)
    assert cap_edge_depth_at_protrusion(scene) == {"method": "edge_depth_at_most_protrusion", "holds": 1, "capped": 1}
    hold, unmeasured = scene["holds"]
    assert hold["edge_depth_m"] == 0.03 and scene["edge_depth_cap"]["capped"] == 1
    assert hold["grip_measurement"]["measured_edge_depth_m"] == pytest.approx(0.04, abs=2e-3)
    assert unmeasured == {"id": "unmeasured", "edge_depth_m": None, "protrusion_m": 0.02, "flags": []}
    # A hold no deeper than it sticks out is left alone.
    hold["edge_depth_m"], hold["protrusion_m"] = 0.01, 0.03
    del hold["grip_measurement"]["measured_edge_depth_m"]
    assert cap_edge_depth_at_protrusion(scene)["capped"] == 0 and hold["edge_depth_m"] == 0.01
