"""The faster hold fusion and mask lifting give exactly the results of the original algorithms."""

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from hold_detection.reconstruction.colmap import lift_mask
from hold_detection.scene.export import fuse_holds


def reference_fuse(observations, scale_m_per_unit=None):
    """
    Fuse observations with the original pairwise algorithm, which compares every group.

    Args:
        observations (list[dict]): observations with optional geometry.
        scale_m_per_unit (float | None): metres per reconstruction unit.

    Returns:
        list[list[dict]]: the groups.
    """
    groups = []
    for item in sorted(observations, key=lambda h: h["id"]):
        geometry = item.get("geometry")
        match = None
        if geometry:
            for group in groups:
                first = group[0]
                if not first.get("geometry") or first["object_kind"] != item["object_kind"]:
                    continue
                if any(member["frame_id"] == item["frame_id"] for member in group):
                    continue
                if item.get("color_lab") and first.get("color_lab"):
                    if np.linalg.norm(np.array(item["color_lab"]) - first["color_lab"]) > 30:
                        continue
                tolerance = 0.04 / scale_m_per_unit if scale_m_per_unit else max(
                    1e-8, float(np.linalg.norm(geometry["extent"])) * 0.15)
                samples = np.asarray(geometry["samples"])
                overlaps = []
                for member in group:
                    other = np.asarray(member["geometry"]["samples"])
                    overlaps.append(min(np.mean(cKDTree(other).query(samples)[0] <= tolerance),
                                        np.mean(cKDTree(samples).query(other)[0] <= tolerance)))
                if min(overlaps) >= 0.15:
                    match = group
                    break
        if match is None:
            groups.append([item])
        else:
            match.append(item)
    return groups


def synthetic_observations(seed):
    """
    Make observations of 25 holds seen from 8 frames, with noise, colors and some without geometry.

    Args:
        seed (int): the random seed.

    Returns:
        list[dict]: the observations.
    """
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0, 3, size=(25, 3))
    observations = []
    for frame in range(8):
        for hold, center in enumerate(centers):
            if rng.random() < 0.3:
                continue
            identity = f"f{frame}:h{hold}"
            item = {"id": identity, "frame_id": f"f{frame}",
                    "object_kind": "volume" if hold % 7 == 0 else "hold",
                    "color_lab": [50 + hold, 10, 5 + rng.normal(0, 8)]}
            if rng.random() < 0.9:
                cloud = center + rng.normal(0, 0.05, size=(rng.integers(5, 60), 3)) + rng.normal(0, 0.02, 3)
                item["geometry"] = {"samples": cloud.tolist(), "extent": np.ptp(cloud, axis=0).tolist()}
            observations.append(item)
    return observations


def test_fused_groups_match_the_original_algorithm():
    for seed in range(6):
        observations = synthetic_observations(seed)
        for scale in (None, 0.5):
            fast = [[item["id"] for item in group] for group in fuse_holds(observations, scale)]
            slow = [[item["id"] for item in group] for group in reference_fuse(observations, scale)]
            assert fast == slow
            assert any(len(group) > 1 for group in fast)


def test_lifted_masks_match_lifting_the_whole_image():
    rng = np.random.default_rng(3)
    depth = rng.uniform(1.98, 2.02, size=(60, 80))
    depth[rng.random(depth.shape) < 0.1] = 0
    camera = {"width": 160, "height": 120, "fx": 150.0, "fy": 150.0, "cx": 80.0, "cy": 60.0,
              "translation": [0.1, -0.2, 0.3], "rotation": np.eye(3).tolist()}
    for top, left, bottom, right in [(10, 12, 30, 40), (0, 0, 8, 9), (52, 70, 60, 80)]:
        mask = np.zeros((120, 160), bool)
        mask[2 * top:2 * bottom, 2 * left:2 * right] = True
        result = lift_mask(depth, mask, camera)
        resized = np.zeros(depth.shape, bool)
        resized[top:bottom, left:right] = True
        valid = np.isfinite(depth) & (depth > 0)
        y, x = np.nonzero(resized & valid)
        z = depth[resized & valid]
        cloud = np.column_stack([((x + 0.5) * 2 - 80) * z / 150, ((y + 0.5) * 2 - 60) * z / 150, z])
        cloud = cloud - np.asarray(camera["translation"])
        indices = np.linspace(0, len(cloud) - 1, min(len(cloud), 128), dtype=int)
        assert np.allclose(result["samples"], cloud[indices])
        ring = binary_dilation(resized, iterations=4) & ~resized & valid
        assert (result["wall_normal"] is None) == (np.count_nonzero(ring) < 6)


def test_lifting_drops_background_depths_and_inconsistent_masks():
    camera = {"width": 160, "height": 120, "fx": 150.0, "fy": 150.0, "cx": 80.0, "cy": 60.0,
              "translation": [0.0, 0.0, 0.0], "rotation": np.eye(3).tolist()}
    depth = np.full((60, 80), 2.0)
    mask = np.zeros((120, 160), bool)
    mask[40:80, 60:100] = True
    clean = lift_mask(depth, mask, camera)
    # A few mask pixels see the room 6 units behind the hold.
    depth[20:22, 30:32] = 8.0
    noisy = lift_mask(depth, mask, camera)
    assert noisy["depth_outlier_fraction"] > 0
    assert np.allclose(noisy["extent"], clean["extent"])
    assert max(noisy["extent"]) < 0.6
    # A mask whose depths disagree everywhere is not lifted at all.
    rng = np.random.default_rng(0)
    assert lift_mask(rng.uniform(1, 3, size=(60, 80)), mask, camera) is None
