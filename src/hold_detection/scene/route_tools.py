"""Pick a route on a photo of the wall and turn the picks into route planner input, offline.

write_route_picker writes one self-contained HTML page: the photo with every hold's box. The
climber clicks the route's holds, its start and finish holds, and downloads selection.json. On a
3D scene the page also downloads route.json, the planner's input, built like build_planner_input
(without observations, which the planner doesn't read). write_planner_input and
write_frontal_planner_input turn a selection into the planner's input, like the API's
planner-input routes.
"""

import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from .frontal_match import frontal_planner_input, normalized_box
from .route_input import build_planner_input

PICKER_MAX_EDGE = 1600


def read_scene_file(path: Path | str) -> dict:
    """
    Read a scene from scene.json or from the analysis folder that contains it.

    Args:
        path (Path | str): scene.json or its folder.

    Returns:
        dict: the scene.
    """
    path = Path(path)
    return json.loads((path / "scene.json" if path.is_dir() else path).read_text(encoding="utf-8"))


def resolve_frame(scene: dict, frame: str | None) -> str:
    """
    Find a 3D scene's frame by ID, by ID prefix such as "frame_00046", or by image name.

    Args:
        scene (dict): the 3D scene.
        frame (str | None): the frame; None means the scene's frontal frame.

    Returns:
        str: the frame ID.

    Raises:
        ValueError: when no single frame fits.
    """
    if frame is None:
        if not scene.get("frontal_frame_id"):
            raise ValueError("This scene has no frontal frame; choose a frame")
        return scene["frontal_frame_id"]
    stem = Path(frame).stem
    frames = {observation["frame_id"] for observation in scene["observations"]}
    found = [frame_id for frame_id in frames if frame_id in (frame, stem) or frame_id.startswith(stem + "-")]
    if len(found) != 1:
        raise ValueError(f"No single frame matches {frame}")
    return found[0]


def picker_holds(scene: dict, frame: str | None = None) -> tuple[list[dict], Path | None]:
    """
    Collect the boxes to show in the picker, and the photo they belong to.

    In 2D, every hold of the photo. In 3D, the holds seen in one frame; holds without a 3D
    position are shown but can't be picked.

    Args:
        scene (dict): a 2D or 3D scene.
        frame (str | None): 3D only: the frame; None means the frontal frame.

    Returns:
        tuple[list[dict], Path | None]: the boxes (id, box, type, pickable) and the photo, if recorded.
    """
    observations = {observation["id"]: observation for observation in scene["observations"]}
    boxes, image = [], None
    if scene["analysis_mode"] == "2d":
        for hold in scene["holds"]:
            if box := normalized_box(hold):
                boxes.append({"id": hold["id"], "box": box, "type": hold.get("hold_type"), "pickable": True})
        sources = [observation.get("source_image") for observation in observations.values()]
    else:
        frame_id = resolve_frame(scene, frame)
        holds = {observation_id: hold for hold in scene["holds"] for observation_id in hold.get("observation_ids", [])}
        sources = []
        for observation in observations.values():
            hold = holds.get(observation["id"])
            if observation.get("frame_id") != frame_id or hold is None or not normalized_box(observation):
                continue
            sources.append(observation.get("source_image"))
            boxes.append({"id": hold["id"], "box": normalized_box(observation), "type": hold.get("hold_type"),
                          "pickable": hold.get("position") is not None})
    image = next((Path(source) for source in sources if source), None)
    return boxes, image


def write_route_picker(scene: Path | str, output: Path | str, frame: str | None = None,
                       image: Path | str | None = None) -> dict:
    """
    Write the route picker page for a scene's photo.

    Args:
        scene (Path | str): scene.json or its analysis folder.
        output (Path | str): the HTML file to write.
        frame (str | None): 3D only: the frame to pick on; None means the frontal frame.
        image (Path | str | None): the photo, when the scene's recorded path is not on this computer.

    Returns:
        dict: the output path, the frame and the number of boxes.
    """
    data = read_scene_file(scene)
    boxes, recorded = picker_holds(data, frame)
    photo = Path(image) if image else recorded
    if photo is None or not photo.is_file():
        raise ValueError(f"The photo {photo} is not on this computer; pass it with --image")
    with Image.open(photo) as source:
        picture = source.convert("RGB")
    picture.thumbnail((PICKER_MAX_EDGE, PICKER_MAX_EDGE), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    picture.save(buffer, "JPEG", quality=88)
    page = PICKER_PAGE.replace("{{TITLE}}", escape(f"{Path(scene).name} · {photo.name}"))
    page = page.replace("{{MODE}}", escape(data["analysis_mode"].upper()))
    page = page.replace("{{IMAGE}}", base64.b64encode(buffer.getvalue()).decode())
    page = page.replace("{{HOLDS}}", json.dumps(boxes).replace("</", "<\\/"))
    # On a 3D scene the page builds the planner input itself, from these hold records.
    pickable = {box["id"] for box in boxes if box["pickable"]}
    base = records = None
    if data["analysis_mode"] == "3d":
        base = {key: value for key, value in data.items() if key not in {"holds", "observations", "frontal_camera"}}
        records = {hold["id"]: hold for hold in data["holds"] if hold["id"] in pickable}
    page = page.replace("{{ROUTE_BASE}}", json.dumps(base, allow_nan=False).replace("</", "<\\/"))
    page = page.replace("{{HOLD_DATA}}", json.dumps(records, allow_nan=False).replace("</", "<\\/"))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return {"output": str(output), "photo": str(photo), "boxes": len(boxes),
            "pickable": sum(box["pickable"] for box in boxes)}


def read_selection(selection: Path | str) -> dict:
    """
    Read a route selection saved by the picker.

    Args:
        selection (Path | str): selection.json with hold_ids, start_hold_ids and top_hold_id.

    Returns:
        dict: the selection.
    """
    data = json.loads(Path(selection).read_text(encoding="utf-8"))
    if not isinstance(data.get("hold_ids"), list) or not isinstance(data.get("start_hold_ids"), list) \
            or not isinstance(data.get("top_hold_id"), str):
        raise ValueError("A selection needs hold_ids, start_hold_ids and top_hold_id")
    return data


def write_planner_input(scene: Path | str, selection: Path | str, output: Path | str) -> dict:
    """
    Write the planner's route scene for holds picked on the scene's own photo.

    Args:
        scene (Path | str): scene.json or its analysis folder.
        selection (Path | str): selection.json from the picker, with this scene's hold IDs.
        output (Path | str): the route scene to write, for the planner CLI or POST /plans.

    Returns:
        dict: the output path and the number of route holds.
    """
    picks = read_selection(selection)
    route = build_planner_input(read_scene_file(scene), picks["hold_ids"], picks["start_hold_ids"],
                                picks["top_hold_id"])
    Path(output).write_text(json.dumps(route, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"output": str(output), "holds": len(route["holds"]), "units": route["units"]}


def write_frontal_planner_input(frontal_scene: Path | str, scene: Path | str, selection: Path | str,
                                output: Path | str, frame: str | None = None) -> dict:
    """
    Write the planner's route scene for holds picked on a frontal photo's 2D analysis.

    Args:
        frontal_scene (Path | str): the 2D scene of the frontal photo, or its analysis folder.
        scene (Path | str): the 3D scene of a photo set that includes the frontal photo.
        selection (Path | str): selection.json from the picker, with 2D hold IDs.
        output (Path | str): the route scene to write.
        frame (str | None): the frontal photo's frame in the 3D scene; None uses the scene's own.

    Returns:
        dict: the output path, the route size, and the picked holds not found in 3D.
    """
    picks = read_selection(selection)
    data = read_scene_file(scene)
    if frame is not None:
        data["frontal_frame_id"] = resolve_frame(data, frame)
        data["frontal_camera"] = None
        cameras = Path(((data.get("wall") or {}).get("reconstruction") or {}).get("camera_model") or "")
        source = next((observation.get("source_image") for observation in data["observations"]
                       if observation["frame_id"] == data["frontal_frame_id"]), None)
        if source and (cameras / "cameras.txt").is_file():
            from ..reconstruction.colmap import read_colmap_cameras
            data["frontal_camera"] = read_colmap_cameras(cameras).get(Path(source).name)
    result = frontal_planner_input(read_scene_file(frontal_scene), data, picks["hold_ids"],
                                   picks["start_hold_ids"], picks["top_hold_id"])
    Path(output).write_text(json.dumps(result["scene"], indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"output": str(output), "holds": len(result["scene"]["holds"]),
            "unmatched_frontal_hold_ids": result["unmatched_frontal_hold_ids"],
            "hold_map": result["hold_map"], "calibration": result["calibration"], "matching": result["matching"]}


PICKER_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Route picker · {{TITLE}}</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; display: flex; height: 100vh; font: 14px/1.45 system-ui, sans-serif; color: #1d1d1f; }
  #side { width: 320px; flex: none; padding: 16px; overflow: auto; border-right: 1px solid #d0d0d5; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  .muted { color: #6e6e73; font-size: 12px; overflow-wrap: anywhere; }
  fieldset { border: 1px solid #d0d0d5; border-radius: 8px; margin: 14px 0; padding: 8px 12px; }
  label { display: block; margin: 4px 0; cursor: pointer; }
  .key { display: inline-block; min-width: 18px; text-align: center; border: 1px solid #c7c7cc;
         border-radius: 4px; font-size: 11px; margin-left: 4px; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; }
  button { font: inherit; padding: 6px 10px; margin: 4px 4px 0 0; border-radius: 6px;
           border: 1px solid #c7c7cc; background: #f5f5f7; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  #status { margin: 10px 0; }
  #status.ready { color: #1a7f37; }
  pre { background: #f5f5f7; padding: 8px; border-radius: 6px; font-size: 11px; white-space: pre-wrap;
        overflow-wrap: anywhere; max-height: 30vh; overflow: auto; }
  #view { flex: 1; overflow: auto; background: #2c2c2e; }
  #stage { position: relative; width: 100%; }
  #stage img { display: block; width: 100%; user-select: none; }
  svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  rect { fill: transparent; stroke: rgba(255,255,255,.75); stroke-width: 1.5px;
         vector-effect: non-scaling-stroke; cursor: pointer; }
  rect:hover { stroke: #0a84ff; stroke-width: 3px; }
  rect.route { stroke: #ffd60a; stroke-width: 3px; fill: rgba(255,214,10,.18); }
  rect.start { stroke: #30d158; stroke-width: 4px; fill: rgba(48,209,88,.25); }
  rect.finish { stroke: #ff453a; stroke-width: 4px; fill: rgba(255,69,58,.25); }
  rect.off { stroke: rgba(160,160,160,.8); stroke-dasharray: 4 3; cursor: not-allowed; }
</style>
</head>
<body>
<div id="side">
  <h1>Route picker</h1>
  <div class="muted">{{MODE}} · {{TITLE}}</div>
  <fieldset>
    <legend>A click marks a</legend>
    <label><input type="radio" name="mode" value="route" checked>
      <span class="swatch" style="background:#ffd60a"></span>route hold<span class="key">R</span></label>
    <label><input type="radio" name="mode" value="start">
      <span class="swatch" style="background:#30d158"></span>start hold, one or two<span class="key">S</span></label>
    <label><input type="radio" name="mode" value="finish">
      <span class="swatch" style="background:#ff453a"></span>finish hold<span class="key">F</span></label>
  </fieldset>
  <p class="muted">Click a marked hold again to unmark it. Start and finish holds are route holds too.
    Dashed grey boxes have no 3D position and can't be picked.</p>
  <label>Zoom <input id="zoom" type="range" min="100" max="400" step="25" value="100"></label>
  <div id="status"></div>
  <button id="download" disabled>Download selection.json</button>
  <button id="route" disabled hidden>Download route.json (planner input)</button>
  <button id="copy" disabled>Copy</button>
  <button id="clear">Clear</button>
  <pre id="out"></pre>
</div>
<div id="view"><div id="stage">
  <img alt="Wall photo" src="data:image/jpeg;base64,{{IMAGE}}">
  <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-label="Hold boxes"></svg>
</div></div>
<script>
const HOLDS = {{HOLDS}};
const ROUTE_BASE = {{ROUTE_BASE}};   // 3D only: the scene without holds, for the planner input
const HOLD_DATA = {{HOLD_DATA}};     // 3D only: the pickable holds' records
const route = [];          // hold IDs in click order
let starts = [];
let finish = null;
const svg = document.querySelector("svg");
const rects = new Map();

// Draw large boxes first, so small boxes on top of them stay clickable.
const area = h => (h.box[2] - h.box[0]) * (h.box[3] - h.box[1]);
for (const hold of [...HOLDS].sort((a, b) => area(b) - area(a))) {
  if (rects.has(hold.id)) continue;
  const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  rect.setAttribute("x", hold.box[0]);
  rect.setAttribute("y", hold.box[1]);
  rect.setAttribute("width", hold.box[2] - hold.box[0]);
  rect.setAttribute("height", hold.box[3] - hold.box[1]);
  const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
  title.textContent = hold.id + (hold.type ? " · " + hold.type : "") + (hold.pickable ? "" : " · no 3D position");
  rect.appendChild(title);
  if (hold.pickable) rect.addEventListener("click", () => pick(hold.id));
  svg.appendChild(rect);
  rects.set(hold.id, {rect, hold});
}

function mode() { return document.querySelector("input[name=mode]:checked").value; }

function pick(id) {
  const inRoute = route.includes(id);
  if (mode() === "route") {
    if (inRoute) unmark(id); else route.push(id);
  } else if (mode() === "start") {
    if (starts.includes(id)) starts = starts.filter(s => s !== id);
    else {
      if (!inRoute) route.push(id);
      if (finish === id) finish = null;
      starts.push(id);
      if (starts.length > 2) starts.shift();
    }
  } else {
    if (finish === id) finish = null;
    else {
      if (!inRoute) route.push(id);
      starts = starts.filter(s => s !== id);
      finish = id;
    }
  }
  render();
}

function unmark(id) {
  route.splice(route.indexOf(id), 1);
  starts = starts.filter(s => s !== id);
  if (finish === id) finish = null;
}

function selection() {
  return {hold_ids: route, start_hold_ids: starts, top_hold_id: finish};
}

// The planner input, built like hold_detection's build_planner_input.
function routeScene() {
  const holds = route.map(id => ({...HOLD_DATA[id], is_start: starts.includes(id), is_top: id === finish,
                                  is_finish: id === finish}));
  return {...ROUTE_BASE, holds, observations: [], start_hold_ids: starts, top_hold_id: finish,
          review: {unknown_type_count: holds.filter(h => (h.hold_type ?? "unknown") === "unknown").length,
                   unmapped_hold_count: 0}};
}

function save(data, name) {
  const blob = new Blob([JSON.stringify(data, null, 2) + "\\n"], {type: "application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}

function render() {
  for (const [id, {rect, hold}] of rects) {
    rect.setAttribute("class", !hold.pickable ? "off" : finish === id ? "finish"
      : starts.includes(id) ? "start" : route.includes(id) ? "route" : "");
  }
  const ready = route.length >= 2 && starts.length >= 1 && finish !== null;
  const status = document.getElementById("status");
  status.textContent = `${route.length} holds · ${starts.length} start · ${finish ? 1 : 0} finish`
    + (ready ? " · ready" : " · needs two or more holds, a start and a finish");
  status.className = ready ? "ready" : "";
  document.getElementById("download").disabled = !ready;
  document.getElementById("route").disabled = !ready;
  document.getElementById("copy").disabled = !ready;
  document.getElementById("out").textContent = JSON.stringify(selection(), null, 2);
}

document.getElementById("download").addEventListener("click", () => save(selection(), "selection.json"));
document.getElementById("route").hidden = ROUTE_BASE === null;
document.getElementById("route").addEventListener("click", () => save(routeScene(), "route.json"));
document.getElementById("copy").addEventListener("click",
  () => navigator.clipboard.writeText(JSON.stringify(selection(), null, 2)));
document.getElementById("clear").addEventListener("click", () => {
  route.length = 0; starts = []; finish = null; render();
});
document.getElementById("zoom").addEventListener("input", event => {
  document.getElementById("stage").style.width = event.target.value + "%";
});
document.addEventListener("keydown", event => {
  const value = {r: "route", s: "start", f: "finish"}[event.key.toLowerCase()];
  if (value) document.querySelector(`input[name=mode][value=${value}]`).checked = true;
});
render();
</script>
</body>
</html>
"""
