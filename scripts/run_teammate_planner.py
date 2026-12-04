"""Validate or run the teammate's metric 3D planner with a DeMoSearch API scene."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Scene JSON or the API response containing its scene object.")
    parser.add_argument("--planner", type=Path, required=True, help="Local checkout of NarezIn/DeMoSearch-planner.")
    parser.add_argument("--planner-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Optional JSON with hold_ids, start_hold_ids and top_hold_id.")
    parser.add_argument("--body", type=Path, help="Climber profile JSON. Defaults to the planner's bodies/me.json.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    planner = args.planner.resolve()
    if not (planner / "planner/schema.py").is_file():
        parser.error("Provide the local planner repository directory.")
    scene = json.loads(args.scene.read_text())
    scene = scene.get("scene", scene)
    if args.selection:
        from hold_detection.scene.route_input import build_planner_input

        selection = json.loads(args.selection.read_text())
        scene = build_planner_input(scene, selection["hold_ids"], selection["start_hold_ids"], selection["top_hold_id"])
    args.output.mkdir(parents=True, exist_ok=True)
    route = (args.output / "route.json").resolve()
    route.write_text(json.dumps(scene, indent=2, allow_nan=False) + "\n")
    python = args.planner_python.absolute()
    validation = """import sys
from planner.schema import RouteFormatError, load_route_model
try:
    route, warnings = load_route_model(sys.argv[1])
except RouteFormatError as error:
    sys.exit(str(error))
print(f"Planner accepted {len(route.holds)} holds in schema {route.schema_version}.")
for warning in warnings:
    print(f"Warning: {warning}")
"""
    checked = subprocess.run([python, "-c", validation, route], cwd=planner)
    if checked.returncode:
        raise SystemExit(checked.returncode)
    if not args.check_only:
        body = args.body.resolve() if args.body else planner / "bodies/me.json"
        result = subprocess.run([
            python, "-m", "planner.cli", route, "--body", body, "--out", args.output.resolve(),
            "--heuristic", "informed", "--budget", str(args.budget), "--workers", str(args.workers),
            "--alternatives", "1", "--no-images", "--no-animation",
        ], cwd=planner)
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
