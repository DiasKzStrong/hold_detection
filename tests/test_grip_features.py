"""Grip features are measured on the reconstructed wall mesh with extract_holds' feature code."""

import numpy as np
import pytest
import trimesh

from hold_detection.reconstruction.colmap import ply_vertex_count
from hold_detection.scene.grip_features import apply_grip_features, measure_grip_features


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
