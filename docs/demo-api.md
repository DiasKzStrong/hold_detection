# Mobile demo HTTP API

Use the [OpenAPI 3.1 specification](openapi.json) for client generation and the
[mobile integration guide](mobile-integration.md) to connect the app. The live
server exposes Swagger UI at `/docs` and the contract at `/openapi.json`.

Regenerate the checked-in contract from the project root after changing the API.

```bash
uv run --locked --extra dev --python 3.12 python scripts/export_openapi.py
```

The API accepts one new capture per request. An analysis job is a capture
submitted for processing with its own status, ID and result. One worker runs
the existing wall pipeline on the GPU. The API stores inputs, results and
worker logs under `DEMO_API_ROOT`, which defaults to `runs/api`.

## Start the server

Use the existing [CUDA wall pipeline environment](wall-pipeline.md#runtime) on
the GPU machine. Install the API dependencies with the same active Python.
Install CUDA COLMAP for 3D and an approved SAM 3 checkpoint for both modes.

```bash
python -m pip install -r scripts/requirements-api.txt
export DEMO_SAM_WEIGHTS=/path/to/sam3.pt
export DEMO_COLMAP=/path/to/colmap
export DEMO_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn hold_detection.api:create_app --factory --host 0.0.0.0 --port 8000
```

To keep SAM 3 loaded between jobs, also set `HOLD_SAM3_SERVER` to a writable directory,
such as `runs/api/.sam3`. The API then starts one SAM 3 server process that every job uses.
Without it, each job loads SAM 3 once.

To get 3D results in metres, set `DEMO_BOLT_SPACING_M` to the gym's distance between neighbouring
bolt holes on grids with horizontal rows, and `DEMO_DIAGONAL_BOLT_SPACING_M` to the same on
diagonal grids (it defaults to the first). The Docker image sets `0.1694` and `0.165` for the test
gym; the first is the planner's value. Each 3D job then measures its scale from the wall's bolt-hole grid (see
[wall-pipeline.md](wall-pipeline.md#metric-scale-and-review-fields)). Without them, or when no grid
is found, 3D results stay in arbitrary units.

For optional grip-type inference, set `DEMO_TYPE_WEIGHTS` to the YOLO checkpoint
and `DEMO_TYPE_IMGSZ` to its input size. The default is 640. A single GPU is
selected for SAM 3, YOLO and COLMAP with `DEMO_GPU_DEVICE`, which defaults to
`0`. The index is relative to the server process’s visible CUDA devices. Run one Uvicorn process
per results directory. Archive results before clearing that directory between demos.

On your local network, use `http://<computer-lan-ip>:8000` from the phone. For
an EC2 demo over the Internet, put the API behind an HTTPS endpoint and restrict
network access to the demo clients. Send `Authorization: Bearer <token>` on
every API request, including the GLB download.

## Upload, poll and download

```bash
curl -H "Authorization: Bearer $DEMO_API_TOKEN" \
  -F mode=2d -F file=@wall.jpg http://localhost:8000/api/v1/analyses
```

For 3D, use `mode=3d` and upload a video such as `wall.mov` or `wall.mp4`, or a photo set:
the close-ups as repeated `photos` parts, plus `frontal_analysis_id`, the ID of a completed 2D
analysis of the frontal photo. The server adds that photo to the set and never drops it when it
samples the set down to 49 photos.

```bash
curl -H "Authorization: Bearer $DEMO_API_TOKEN" -F mode=3d -F frontal_analysis_id=<2D job id> \
  -F photos=@close_01.jpg -F photos=@close_02.jpg -F photos=@close_03.jpg \
  http://localhost:8000/api/v1/analyses
```

In 2D, `image.gravity_available` says whether the photo carries the iPhone's gravity reading,
which gives a 3D analysis that includes it its up direction.
The multipart request must have a Content-Length. The upload limit defaults
to 200 MiB and the pending job limit to eight, including the running task.
Tune these with `DEMO_MAX_UPLOAD_MB` and `DEMO_MAX_PENDING_JOBS`. A full queue
returns HTTP 429.

1. A successful upload returns HTTP 202 with `id`, `mode`, `status` and `status_url`.
2. Poll `status_url` with GET. States are `queued`, `running`, `succeeded` and `failed`.
3. A successful poll includes the exported `scene` object, `image` dimensions
   and `image_url` for 2D, or `glb_url` for 3D. Resolve relative URLs against the API base URL.
4. A failed job includes an `error`. Look up `<job-id>/worker.log` on the
   server for details. The server marks interrupted jobs as failed after restart.
   Resubmit the capture to try again. Completed results persist on disk.

In 2D, download and display the prepared JPEG at `image_url` with the same
authorization header. It uses the exact orientation and size underlying the
detections. For older completed jobs without an `image_url`, use the original
EXIF-oriented upload. Draw markers with normalized `holds[].position` and
rectangles with pixel `observations[].bbox_xyxy` scaled from the returned
`image.width` and `image.height` to the displayed image. Include the image's
offset if the preview adds padding.

In 3D, download `glb_url` to the phone with the same authorization header and
load the local file in the 3D viewer. Place markers at the non-null values in
`holds[].position_glb`. The GLB and positions use the same axes. Check `units`
before displaying distances. Uncalibrated runs use arbitrary units.

## Prepare input for the route planner

After the analysis succeeds, the app or the route grouping component can select
candidate holds and supply one or two start IDs and a finish ID. Post this JSON with the same
Bearer token to `POST /api/v1/analyses/{job_id}/planner-input`.

```json
{
  "hold_ids": ["hold_a", "hold_b", "hold_c"],
  "start_hold_ids": ["hold_a"],
  "top_hold_id": "hold_c"
}
```

The `scene` field in the response keeps the versioned scene format and contains
the selected holds, their observations and the start/finish flags. It preserves
measured positions, types, colors and units. Pass that scene to the route
planner. The API keeps the original analysis, and the route planner supplies
the ordered route. Render that route by matching returned hold IDs against the
original scene. Unknown IDs, overlapping start/finish roles, and holds without
usable positions return HTTP 422. A job that has yet to succeed returns HTTP 409.

A 2D scene uses relative image coordinates with positive Y down. A 3D scene can
use arbitrary units and have an unresolved up axis. Any planner that requires
metric, Y-up geometry must check `units` and `up_axis` before using the scene.

### Holds picked on the frontal photo

For a 3D photo set submitted with `frontal_analysis_id`, post the same JSON with the **2D** hold
IDs of the frontal analysis to `POST /api/v1/analyses/{3d job id}/frontal-planner-input`. The
server matches them to 3D holds through the frontal photo's frame (its scene names it in
`frontal_frame_id`): first by overlapping hold boxes, then by projecting 3D holds into the
frontal camera. The response has the planner `scene` with 3D hold IDs, `hold_map` (each matched
2D hold, its 3D hold and the method, `box` or `projection`), `unmatched_frontal_hold_ids` (left
out of the scene) and `calibration` (`scale_source`, `up_source`). A start or finish hold without a
3D match, an unknown scale or an unknown up direction returns HTTP 422 with the reason.

On the wall C test set (46 close-ups plus the frontal photo `blue_v5.HEIC`), 116 of the 119
frontal holds matched: 95 by box and 21 by projection. The whole flow took about 1 minute for
2D and 4.7 minutes for 3D, before grip features were added to the export (about 30 s more).

### Pick routes offline

`route-picker` writes a self-contained HTML page with a scene's photo and hold boxes. Open it in
Chrome, click the route's holds, then its one or two start holds and its finish hold, and
download `selection.json`. On a 3D scene, pick on a frame such as the frontal photo's
(`--frame frame_00046`); the page also downloads `route.json`, the planner input, ready for
`python -m planner.cli route.json --body bodies/me.json`.

```bash
python -m hold_detection.cli route-picker runs/wallC --frame frame_00046 --output pick.html
python -m hold_detection.cli planner-input runs/wallC selection.json --output route.json
python -m hold_detection.cli frontal-planner-input runs/frontal runs/wallC selection.json --output route.json
```

`planner-input` takes the scene's own hold IDs; `frontal-planner-input` takes a frontal photo's 2D
hold IDs and matches them like the API route. These need the project's Linux environment (WSL
or the Docker image).

## Missing numeric measurements

Both analysis results and planner inputs report unavailable measurements as
`null`, never as a placeholder such as zero. A zero is a measured value.
Exclude null values from physical calculations and hide them in the UI.
Generated clients must keep these fields nullable. In 2D, render the prepared
JPEG with normalized XY positions.

See the [2D photo response](examples/analysis_2d.json) and
[calibrated 3D response](examples/analysis_3d.json). These examples are also
available for `GET /api/v1/analyses/{job_id}` in Swagger.

## Develop the app without a GPU

Use an explicit replay server for app integration. Save a schema 5.0
`scene.json` from a compatible Colab run in each mode you want to test.

```text
replay/
├── 2d/
│   ├── scene.json
│   └── image.jpg
└── 3d/
    ├── scene.json
    └── wall.glb
```

For `2d/image.jpg`, copy the prepared JPEG referenced by
`capture/capture.json` under the Colab run's `capture/` directory. For
`3d/wall.glb`, copy the GLB from the same export as the 3D scene. You may
supply one mode or both. Keep the fixture files in place while running the API.

From the project root, in the project's Python environment:

```bash
python -m pip install -r scripts/requirements-api.txt
export DEMO_API_REPLAY_ROOT=/path/to/replay
export DEMO_API_ROOT=runs/api-replay
export DEMO_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn hold_detection.api:create_app --factory --host 127.0.0.1 --port 8000
```

`GET /healthz` reports the process status, configured modes and
`result_source`. Successful analysis results carry `result_source: "replay"`
or `"inference"`. The upload, polling and authenticated GLB download endpoints
are the same. In replay mode, submit the exact prepared JPEG bytes for 2D so the
overlay matches the image. A 3D video upload returns the configured 3D fixture.
Replay results should be labeled as saved results in the app. For analysis of
new media, unset `DEMO_API_REPLAY_ROOT` and start the GPU server as described above.
