"""Select a route candidate graph from a completed analysis scene."""

from math import isfinite


def build_planner_input(scene, hold_ids, start_hold_ids, top_hold_id):
    """Preserve measured scene data and set the start and finish explicitly."""
    holds = {hold["id"]: hold for hold in scene["holds"]}
    selected = set(hold_ids)
    starts = set(start_hold_ids)
    if len(selected) != len(hold_ids) or len(starts) != len(start_hold_ids):
        raise ValueError("Hold IDs and start IDs must each be unique.")
    missing = selected - holds.keys()
    if missing:
        raise ValueError("Unknown hold IDs: " + ", ".join(sorted(missing)))
    if not 1 <= len(starts) <= 2 or not starts <= selected or top_hold_id not in selected or top_hold_id in starts:
        raise ValueError("Choose one or two start holds and a distinct finish from the selection.")

    dimensions = 3 if scene["analysis_mode"] == "3d" else 2
    route_holds = []
    for hold_id in hold_ids:
        hold = holds[hold_id]
        position = hold.get("position")
        if (not isinstance(position, list) or len(position) != dimensions
                or any(type(value) not in (int, float) or not isfinite(value) for value in position)):
            raise ValueError(f"Selected hold {hold_id} has no usable {scene['analysis_mode'].upper()} coordinates.")
        is_top = hold_id == top_hold_id
        route_holds.append({**hold, "is_start": hold_id in starts, "is_top": is_top, "is_finish": is_top})
    observation_ids = {obs_id for hold in route_holds for obs_id in hold.get("observation_ids", [])}
    return {
        **scene,
        "holds": route_holds,
        "observations": [obs for obs in scene.get("observations", []) if obs.get("id") in observation_ids],
        "start_hold_ids": start_hold_ids,
        "top_hold_id": top_hold_id,
        "review": {
            "unknown_type_count": sum(hold.get("hold_type", "unknown") == "unknown" for hold in route_holds),
            "unmapped_hold_count": 0,
        },
    }
