"""Examples for the completed 2D and 3D analysis responses."""


def analysis_examples(prefix: str) -> dict:
    """
    Build the OpenAPI examples for a completed 2D photo and a calibrated 3D wall.

    Unavailable measurements are null, exactly as the API returns them.

    Args:
        prefix (str): API path prefix used to build the artifact URLs, e.g. "/api/v1/analyses".

    Returns:
        dict: OpenAPI examples keyed by name ("photo2d", "wall3d"), each with a summary and a value.
    """
    photo_id = "5f2efefb-816e-4cb7-b12e-81ce41d93a4b"
    video_id = "d1875724-7548-4a24-814a-7a5e82f3def3"
    glb_url = f"{prefix}/{video_id}/wall.glb"
    photo_scene = {
        "schema_version": "5.0", "analysis_mode": "2d", "units": "normalized_image", "up_axis": None,
        "wall_bottom_height": None, "wall": {"glb_path": None, "scale_m_per_unit": None},
        "holds": [{
            "id": "hold_a", "position": [0.5, 0.75], "position_glb": None, "height_m": None,
            "hold_type": "unknown", "hold_type_confidence": None, "mean_color": [65, 110, 170],
            "observation_ids": ["frame_00000:hold_a"],
        }],
        "observations": [{"id": "frame_00000:hold_a", "bbox_xyxy": [300, 340, 340, 380]}],
        "start_hold_ids": [], "top_hold_id": None,
    }
    video_scene = {
        "schema_version": "5.0", "analysis_mode": "3d", "units": "meters", "up_axis": "y",
        "source_file": "wall_upright.glb", "wall_object": "wall", "wall_bottom_height": 0,
        "height_reference": "mesh_bottom_percentile",
        "wall": {"glb_path": glb_url, "glb_up_axis": "y", "scale_m_per_unit": 0.5},
        "holds": [{
            "id": "hold_a", "position": [0.3, 0.8, 0.1], "position_glb": [0.3, 0.8, 0.1], "height_m": 0.8,
            "hold_type": "jug", "hold_type_confidence": 0.87, "mean_color": [65, 110, 170],
            "wall_normal": [0, 0, 1], "wall_angle_deg": 0, "wall_kind": "vertical",
            "footprint_m": [0.12, 0.08], "protrusion_m": 0.03, "edge_depth_m": None,
            "geometry_status": "multi_view", "geometry_reliable": False, "needs_review": True,
            "flags": ["grip_surface_metrics_unavailable"],
        }],
        "observations": [], "start_hold_ids": [], "top_hold_id": None,
        "limitations": ["occluded_grip_metrics_unavailable"],
    }
    return {
        "photo2d": {"summary": "2D photo with normalized XY coordinates", "value": {
            "id": photo_id, "status": "succeeded", "mode": "2d", "result_source": "inference",
            "scene": photo_scene, "image": {"width": 640, "height": 480},
            "image_url": f"{prefix}/{photo_id}/image.jpg", "glb_url": None,
        }},
        "wall3d": {"summary": "Calibrated 3D wall with a GLB and partial grip measurements", "value": {
            "id": video_id, "status": "succeeded", "mode": "3d", "result_source": "inference",
            "scene": video_scene, "image": None, "image_url": None,
            "glb_url": glb_url,
        }},
    }
