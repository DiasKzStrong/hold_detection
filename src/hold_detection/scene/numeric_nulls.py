"""Format missing scalar numbers as zero for clients that require numeric values."""

SCENE_NUMBERS = ("wall_bottom_height", "wall_bottom_raw_min")
HOLD_NUMBERS = (
    "height_m", "wall_angle_deg", "protrusion_m", "grip_area_m2", "slope_deg",
    "incut_angle_deg", "edge_depth_m", "n_faces", "surface_area_m2",
    "wall_like_area_frac", "plane_inliers", "height_3d", "height_from_wall_bottom",
    "aabb_volume_m3", "volume_m3", "hold_type_confidence",
)


def zero_fill_numeric_nulls(scene):
    """Return a client view and identify its placeholders by JSON Pointer."""
    filled = []

    def convert(record, fields, path):
        result = record.copy()
        for field in fields:
            if field in record and record[field] is None:
                result[field] = 0
                filled.append(f"{path}/{field}")
        return result

    result = convert(scene, SCENE_NUMBERS, "")
    result["holds"] = []
    for index, hold in enumerate(scene["holds"]):
        path = f"/holds/{index}"
        converted = convert(hold, HOLD_NUMBERS, path)
        correspondence = hold.get("mesh_correspondence")
        if isinstance(correspondence, dict):
            converted["mesh_correspondence"] = convert(
                correspondence, ("distance_m",), path + "/mesh_correspondence",
            )
        result["holds"].append(converted)
    wall = convert(scene["wall"], ("scale_m_per_unit",), "/wall")
    reconstruction = wall.get("reconstruction")
    if isinstance(reconstruction, dict):
        wall["reconstruction"] = convert(reconstruction, ("scale_m_per_unit",), "/wall/reconstruction")
    result["wall"] = wall
    if "observations" in scene:
        result["observations"] = []
        for index, observation in enumerate(scene["observations"]):
            path = f"/observations/{index}"
            converted = convert(observation, ("hold_type_confidence", "detection_confidence"), path)
            geometry = observation.get("geometry")
            if isinstance(geometry, dict):
                converted["geometry"] = convert(geometry, ("protrusion",), path + "/geometry")
            result["observations"].append(converted)
    result["zero_filled_fields"] = filled
    return result
