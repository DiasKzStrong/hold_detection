from hold_detection.scene.numeric_nulls import zero_fill_numeric_nulls


def test_zero_fill_only_explicit_null_scalars_and_preserve_original_scene():
    scene = {
        "wall_bottom_height": None,
        "wall": {"scale_m_per_unit": None, "glb_path": None, "reconstruction": {"scale_m_per_unit": None}},
        "holds": [{
            "id": "hold_a", "height_m": None, "hold_type": None, "position_glb": None,
            "two_hands": None, "grip_area_m2": None, "wall_angle_deg": 0, "protrusion_m": 0.02,
            "mesh_correspondence": {"distance_m": None},
        }],
        "observations": [{"id": "observation_1", "hold_type_confidence": None, "geometry": {"protrusion": None}}],
        "top_hold_id": None,
    }

    result = zero_fill_numeric_nulls(scene)

    assert result["holds"] == [{
        "id": "hold_a", "height_m": 0, "hold_type": None, "position_glb": None,
        "two_hands": None, "grip_area_m2": 0, "wall_angle_deg": 0, "protrusion_m": 0.02,
        "mesh_correspondence": {"distance_m": 0},
    }]
    assert result["wall"]["scale_m_per_unit"] == result["wall"]["reconstruction"]["scale_m_per_unit"] == 0
    assert result["wall"]["glb_path"] is result["top_hold_id"] is None
    assert result["observations"][0]["geometry"]["protrusion"] == 0
    assert set(result["zero_filled_fields"]) == {
        "/wall_bottom_height", "/holds/0/height_m", "/holds/0/grip_area_m2",
        "/wall/scale_m_per_unit", "/wall/reconstruction/scale_m_per_unit", "/observations/0/hold_type_confidence",
        "/holds/0/mesh_correspondence/distance_m", "/observations/0/geometry/protrusion",
    }
    assert scene["holds"][0]["grip_area_m2"] is scene["wall"]["scale_m_per_unit"] is None
