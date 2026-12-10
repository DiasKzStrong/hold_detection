# DeMoSearch demo web app: specification

Status: draft of 2026-12-07. The web app lives in its own repository. This file is the contract
between that app, this wall-analysis API and the route planner API. Parts marked **Planned** are not
built yet; their request and response shapes are proposals and may change. Build against them with
mocks, and check this file again before wiring them up. Parts marked **Optional, later** are not
built and not needed for the demo: skip them for now.

The product flow behind this spec is in [demo-app-plan.md](demo-app-plan.md).

## What the app does

A climber wants a planned beta for **one** route on a wall. The climber:

1. photographs the route from the front, once, and takes 20–40 overlapping close-ups of the wall;
2. uploads them;
3. taps the route's holds on the frontal photo and marks the start and finish holds;
4. gets the planned moves, drawn on the frontal photo.

## Architecture

```text
phone or laptop browser
        │  same origin, no tokens in the browser
        ▼
web app server (for example the Vite dev server, run with --host for phones on the Wi-Fi)
        ├── /api/v1/*   → wall API      http://127.0.0.1:8000  (this repository, GPU, Docker)
        └── /planner/*  → planner API   http://127.0.0.1:8001  (DeMoSearch-planner, CPU)
```

- **Proxy both APIs from the app's own origin.** Neither API sends CORS headers, so a browser page
  on another origin cannot call them. A dev-server proxy (Vite `server.proxy`) solves this without
  API changes.
- **Keep the bearer tokens out of the browser.** The proxy adds `Authorization: Bearer <token>`
  from server-side environment variables: `DEMO_API_TOKEN` for the wall API and
  `PLANNER_API_TOKEN` for the planner. Strip the `/planner` prefix when forwarding.
- Both APIs run on the GPU laptop. Start the wall API with `docker compose up -d` in this
  repository, and the planner with the command in the planner README.
- Allow large uploads through the proxy: a 3D upload is 40 photos of 2–5 MB each.

## Screens

### 1. Upload

- **Frontal photo:** one file input. It must show every hold of the route.
- **Close-ups:** one multiple-file input. Ask for 20–40 photos that overlap by about two thirds,
  taken while walking along the wall, all of the same wall section as the frontal photo.
  Accept at most 48 for now: COLMAP in the current image aborts with 50 or more photos.
- Show thumbnails only for formats the browser can display (see [Photos](#photos)). For HEIC on
  Chrome, Edge and Firefox, show the file name instead.
- Submit the frontal photo first (step 1 below). Start the 3D upload right after, without waiting
  for the climber.

### 2. Hold picker

- Show the prepared frontal image from the 2D analysis, never the uploaded file.
- Draw every detected hold as its box. The climber taps holds to add or remove them from the route.
- Then the climber marks one or two **start** holds and one **finish** hold among the selected
  holds.
- **Scale** is measured automatically from the wall's bolt-hole (T-nut) grid in the 3D photos, and
  the **up direction** from the photos' gravity reading. **Optional, later** fallbacks (see step 3): when
  the scale is unknown, the climber taps the centres of two bolt holes on one straight line of
  neighbouring holes, several holes apart, and enters how many gaps lie between them (offer zoom:
  a bolt hole is about 1 cm wide); when the up direction is unknown, the climber taps two points
  on something vertical, such as a pillar edge, lower point first.
- A "Plan route" button is enabled once holds, start and finish exist.

### 3. Progress

- Show the 3D job's status while it runs; it usually finishes while the climber is still picking.
- Then show the planner job's status.
- On failure, show the error text and the job ID.

### 4. Result

- Draw the planned moves on the frontal image: number each move and colour by limb
  (LH, RH, LF, RF).
- List the moves as text: limb, target hold, move type and technique labels.
- On `no_route`, show the planner's message.
- Optional and later: a 3D view of `wall.glb`.

## API sequence

All paths below are as seen by the browser through the proxy.

### Step 1 · 2D analysis of the frontal photo (available)

```http
POST /api/v1/analyses
Content-Type: multipart/form-data
mode=2d, file=<frontal photo with its original file name>
```

Response `202`: `{"id", "mode", "status": "queued", "status_url"}`. Keep the `id`.

Poll `GET {status_url}` about once per second until `status` is `succeeded` or `failed`.
On success the body also has:

- `image`: `{"width", "height"}` of the prepared JPEG, in pixels.
- `image_url`: the prepared JPEG. Fetch it through the proxy and display it.
- `scene.holds[]`: one entry per detected hold.
  - `id`: an opaque string, such as `hold_4983a8d0acac`.
  - `position`: the centre as `[x, y]`, each from 0 to 1 of the image.
  - `observation_ids[0]`: the ID of the observation that has the hold's box.
  - `object_kind`: `hold` or `volume`. Volumes are selectable like holds; draw them differently.
  - `hold_type`, `mean_color` (RGB, 0–255): optional styling, for example a colour filter.
- `scene.observations[]`: has `id` and `bbox_xyxy` (`[x1, y1, x2, y2]` in prepared-image pixels).

To draw a hold's box, find its observation and scale the box by `displayed width / image.width`.
Treat every `null` measurement as "not measured", never as 0.

`image.gravity_available` (boolean) says whether the photo carries the phone's gravity reading.
When it is `false`, the 3D wall may come back without an up direction (see step 3).

Measured on the laptop with the SAM 3 server: about **26 s** from upload to `succeeded` for one
iPhone photo with 134 holds.

### Step 2 · 3D analysis from photos (available)

The request reuses the frontal photo from step 1, so it is not uploaded twice:

```http
POST /api/v1/analyses
Content-Type: multipart/form-data
mode=3d
frontal_analysis_id=<id from step 1>
photos=<close-up 1>, photos=<close-up 2>, …   (one part per photo, original file names)
```

- Step 1 must have succeeded first; otherwise the answer is `409`.
- The server adds the frontal photo to the set and never drops it. More than 48 close-ups are
  sampled evenly down to 48.
- A video still works as before (`file=<video>`, without `frontal_analysis_id`).

The response and polling work as in step 1. On success the body has `glb_url`, a 3D `scene` and
`frontal_analysis_id`. The app needs nothing from that scene until step 3; `scene.units` is
`meters` and `scene.up_axis` is `y` when calibration worked.

Measured on the laptop on 2026-12-07 with 46 wall C close-ups plus the frontal photo: **4.7
minutes** from upload to `succeeded`, before grip features were added to the export (about 30 s more).

### Step 3 · Route to planner input (available)

When both jobs have succeeded and the climber presses "Plan route":

```http
POST /api/v1/analyses/{3d id}/frontal-planner-input
Content-Type: application/json

{
  "hold_ids": ["hold_…", "…"],
  "start_hold_ids": ["hold_…"],
  "top_hold_id": "hold_…"
}
```

- The hold IDs are the **2D** IDs from step 1. Use one or two start holds. The finish hold must be
  among `hold_ids`.

Response `200`:

```json
{
  "scene": { "…": "planner input: metres, Y up, only the selected holds, 3D hold IDs" },
  "hold_map": [{"frontal_hold_id": "hold_…", "hold_id": "hold_…", "method": "box", "iou": 0.89}],
  "unmatched_frontal_hold_ids": ["hold_…"],
  "calibration": {"scale_source": "bolt_grid", "up_source": "photo_gravity"},
  "result_source": "inference"
}
```

- `hold_map` links each selected 2D hold to its 3D hold. Keep it to draw the plan in step 5.
  `method` is `box` when the hold boxes of both analyses overlap, or `projection` when the 3D
  hold was found in other photos and its centre falls in the 2D box (`iou` is then null).
- An unmatched hold was not found in 3D and is left out of the scene. Show it greyed out and say
  so. The route can still be planned without it. On wall C, 116 of 119 frontal holds matched.
- `409`: the 3D analysis has not succeeded yet.
- `422` with a `detail` message: a start or finish hold has no 3D match, the 3D analysis has no
  frontal photo, the scale is unknown (no bolt grid found), or the up direction is unknown. Show
  the message. For a missing match, let the climber pick another start or finish hold.

**Optional, later:** fallbacks for an unknown scale or up direction. The climber taps two bolt holes and
enters the number of gaps between them (`bolts_px`, `bolt_gaps`), or taps two points on something
vertical, lower one first (`vertical_px`), in prepared-image pixels. They need the 3D scene to be
exported again with the new scale or up direction, which takes about a minute, so they will likely
become a separate calibration job. Neither has been needed on the test walls: every iPhone photo
carries the gravity reading, and both grid types are found.

The existing `POST /api/v1/analyses/{id}/planner-input` takes **3D** hold IDs. It is not useful to
this app.

### Step 4 · Plan (available)

```http
POST /planner/plans
Content-Type: application/json

{"scene": <scene from step 3>, "budget": 500}
```

- `budget` is the number of search states the planner may expand. 500 is the planner API's default
  and its maximum. Wall C needed up to 361 (yellow V3); with 100, yellow and blue end in `no_route`.
- `body` is optional and defaults to the demo climber profile. A profile form can come later; its
  fields are `height_m`, `arm_span_m`, `leg_length_m`, `weight_kg` and `sex`.
- Response `202`: `{"id", "status": "queued", "status_url": "/plans/{id}"}`. Prefix `/planner`
  when polling through the proxy.
- Poll until `succeeded`, `no_route` or `failed`. A `429` response means the queue is full: honour
  `Retry-After`. A `422` response means the scene was rejected; show the `detail`.
- The default planner timeout is 600 s (`PLANNER_TIMEOUT_S`).

### Step 5 · Draw the plan

On `succeeded`, use `beta.betas[0]`, the cheapest beta:

- `moves[]`: in order. Each move has:
  - `limbs`, for example `["RH"]`;
  - `to_hold`, a **3D** hold ID, or a smear spot, or `null` for `foot_off`;
  - `contact`: `hand`, `toe`, `heel` or `smear`;
  - `move_type`;
  - `labels`, for example `["drop knee", "lock-off"]`.
- Map `to_hold` to the 2D hold with `hold_map`, then draw on that hold's box.
- **Smears** are feet on the bare wall. Their IDs are keys of `beta.smear_spots` and have no 2D
  box. List them as text for now.
- **Start position:** `start.state` is a string such as `LH 005 RH 005 LF 002 RF 001` of
  *short* hold IDs. **Planned (planner):** structured start contacts with full hold IDs. Until then,
  show the start holds the climber picked.
- On `no_route`, show `beta.search.message`.

## Photos

Results of the upload tests on 2026-12-06, with the iPhone HEIC test photos, two JPEGs and an
iPhone on iOS 18.6.2:

| Check | Result |
|---|---|
| Chrome 158 and Edge 158 on Windows: multipart upload of HEIC | Bytes arrive unchanged (SHA-256 equal); gravity reading intact |
| `File.type` for `.HEIC` on Chrome and Edge | Empty string |
| `<img>` of a HEIC file on Chrome and Edge | Cannot display |
| iPhone photos (HEIC) | All carry the gravity reading (Apple MakerNote tag 0x0008), in the first 7 KB of the file |
| JPEG test photos from other sources | No gravity reading |
| iPhone, picking from Photos, all five `accept` variants (`image/*`, none, HEIC by MIME type, HEIC by extension, `image/*` with `multiple`) | iOS converts every photo to JPEG (`IMG_6292.jpeg`, type `image/jpeg`), but EXIF, the Apple MakerNote and the gravity reading survive in all five, also when picking several photos |

What the app must do:

- **Never filter files by MIME type.** Chrome and Edge report an empty type for HEIC. Check the file
  extension instead, case-insensitively: `.heic .heif .jpg .jpeg .png .webp` for photos.
- **Never display the uploaded HEIC.** Display the prepared JPEG from `image_url`.
- **Send each file's original name.** The API chooses the decoder from the extension and rejects
  other extensions with `415`.
- Use `accept="image/*"`. On the iPhone every variant behaved the same: the upload is a JPEG that
  keeps the gravity reading. Expect `.jpeg` files from iPhones and `.HEIC` files from desktops.
- The demo runs in Chrome on a laptop, with the iPhone photos copied to it, so uploads are HEIC
  files. The iPhone test ran in the Claude iOS app (WebKit, the same photo picker as Safari) and
  only matters if climbers later upload from their phones.
- Android photos have no Apple gravity reading. Expect `gravity_available: false` there; the
  optional vertical-line tap would cover it later.
- The wall API limits one upload to 200 MiB by default (`DEMO_MAX_UPLOAD_MB`). Keep 3D uploads
  under that. Show a clear error on `413`.

The test page reads the picked files on the phone and uploads nothing:
<https://claude.ai/artifact/5NZPTNwKA86gxgN26ejAds>.

## Developing without the GPU laptop

- The wall API has a replay mode that serves saved results without a GPU
  (`DEMO_API_REPLAY_ROOT`, see [demo-api.md](demo-api.md)).
- Mock the **Planned** parts with the shapes above.
- The OpenAPI contract is in [openapi.json](openapi.json); the running API also serves it at
  `/openapi.json` and Swagger UI at `/docs`.

## Out of scope for the demo

- Accounts and storing results between visits.
- Choosing a route by colour automatically. A later "select same colour" helper can use each hold's
  `mean_color`.
- The 3D viewer, unless time allows.
