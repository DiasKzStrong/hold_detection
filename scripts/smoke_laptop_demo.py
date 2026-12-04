"""Submit a capture, download its artifacts and optionally check planner inputs."""

import argparse
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["2d", "3d"])
    parser.add_argument("capture", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--selection", type=Path, help="JSON request for the planner-input endpoint.")
    parser.add_argument("--reference", type=Path, help="Reference planner scene, such as the team's Blue V5 JSON.")
    args = parser.parse_args()
    token = os.environ.get("DEMO_API_TOKEN")
    if not token:
        parser.error("Set DEMO_API_TOKEN before running the smoke test.")
    base = args.base_url.rstrip("/") + "/"

    def request(path, data=None, content_type=None):
        url = urljoin(base, path)
        if urlsplit(url)[:2] != urlsplit(base)[:2]:
            raise ValueError("API returned an artifact URL on a different origin")
        headers = {"Authorization": f"Bearer {token}"}
        if content_type:
            headers["Content-Type"] = content_type
        try:
            with urlopen(Request(url, data=data, headers=headers), timeout=120) as response:
                return response.read()
        except HTTPError as error:
            raise RuntimeError(f"{path}: HTTP {error.code} {error.read().decode(errors='replace')}") from error

    health = json.loads(request("/healthz"))
    if health["result_source"] != "inference" or args.mode not in health["modes"]:
        raise RuntimeError("The smoke test requires a live inference server and the requested mode")
    boundary = uuid4().hex
    prefix = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="mode"\r\n\r\n{args.mode}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="capture{args.capture.suffix}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    with args.capture.open("rb") as media:
        body = prefix + media.read() + f"\r\n--{boundary}--\r\n".encode()
    job = json.loads(request("/api/v1/analyses", body, f"multipart/form-data; boundary={boundary}"))
    print(f"Job {job['id']}: queued", flush=True)
    deadline = time.monotonic() + args.timeout
    last = "queued"
    while time.monotonic() < deadline:
        result = json.loads(request(job["status_url"]))
        status = result["status"]
        if status != last:
            print(f"Job {job['id']}: {status}", flush=True)
            last = status
        if status == "failed":
            raise RuntimeError(result.get("error", "Analysis failed"))
        if status == "succeeded":
            break
        time.sleep(2)
    else:
        raise TimeoutError(f"Job {job['id']} exceeded the smoke test polling limit")
    args.output.mkdir(parents=True, exist_ok=True)
    scene = result["scene"]
    (args.output / "scene.json").write_text(json.dumps(scene, indent=2) + "\n")
    url_key, filename = ("image_url", "image.jpg") if args.mode == "2d" else ("glb_url", "wall.glb")
    (args.output / filename).write_bytes(request(result[url_key]))
    if args.selection:
        prepared = json.loads(request(job["status_url"] + "/planner-input", args.selection.read_bytes(), "application/json"))
        scene = prepared["scene"]
        (args.output / "planner-scene.json").write_text(json.dumps(scene, indent=2) + "\n")
    print(f"Holds: {len(scene['holds'])} | Units: {scene.get('units')} | Up axis: {scene.get('up_axis')}")
    if args.reference:
        reference = json.loads(args.reference.read_text())
        missing = sorted(reference.keys() - scene.keys())
        hold_fields = {key for hold in reference["holds"] for key in hold}
        missing_hold_fields = sorted({key for hold in scene["holds"] for key in hold_fields - hold.keys()})
        differences = {key: {"reference": reference.get(key), "api": scene.get(key)}
                       for key in ("schema_version", "units", "up_axis") if reference.get(key) != scene.get(key)}
        print(json.dumps({"missing_scene_fields": missing, "missing_hold_fields": missing_hold_fields,
                          "contract_differences": differences}, indent=2))
        if not scene["holds"] or missing or missing_hold_fields or differences:
            raise SystemExit("The saved scene needs planner compatibility review.")


if __name__ == "__main__":
    main()
