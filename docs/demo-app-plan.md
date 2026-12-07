# Demo web app plan

Status: plan agreed on 2026-12-05. Steps not marked **done** are not built yet.

This plan describes how the demo web app uses hold-detection and the route planner. It also lists
the changes this repository needs. The route planner lives in the separate DeMoSearch-planner
repository.

## Goal

A climber uploads photos of one wall and gets a planned beta for **one** route. A wall usually
holds many routes. Detection still runs on the whole wall, because SAM 3 finds every hold in one
pass and COLMAP needs the whole scene. The climber's selection decides which holds the planner
receives.

## Flow

1. **Upload.** The climber uploads:
   - one **frontal photo** that shows every hold of the route;
   - overlapping **close-up photos** of the same wall for 3D.
2. **2D detection on the frontal photo.** Run a 2D analysis with
   `POST /api/v1/analyses` and `mode=2d`. This exists today.
3. **Pick the route.** The web app draws the detected holds on the prepared frontal image
   (`GET /api/v1/analyses/{id}/image.jpg`). The climber taps the route's holds, one or two start
   holds and the finish hold. A later "select same color" helper can use each hold's `mean_color`.
4. **3D reconstruction.** It runs in the background while the climber picks. It uses all the
   photos, **including the frontal photo**. COLMAP can't reconstruct only the selected holds: it
   needs the whole scene to place the cameras, and its cost does not depend on the hold count.
5. **Link the picks to 3D.** Every 3D observation records its `frame_id` and `bbox_xyxy`, and
   `capture/capture.json` maps each frame to its source file. Match each tapped 2D hold to the 3D
   hold whose observation in the frontal frame overlaps it most. Match by overlap, not exact
   equality: 3D observations use the undistorted image.
6. **Calibrate.** Give the 3D scene metre scale and an up direction (see
   [Calibration](#calibration)).
7. **Planner input.** Send the matched 3D hold IDs to
   `POST /api/v1/analyses/{id}/planner-input` (`hold_ids`, `start_hold_ids`, `top_hold_id`).
   This exists today and keeps only the selected holds.
8. **Plan.** Send that scene to the planner API (`POST /plans`, then poll `GET /plans/{plan_id}`).
   Draw the returned route by hold ID.

## Changes in hold-detection

| Change | Size | Status |
|---|---|---|
| Raise the default photo/video frame limit from 48 to 80 (`prepare_capture`, `analyze_wall`, CLI, notebook, docs) | small | **done** on branch `simon`, uncommitted |
| Keep SAM 3 loaded in one long-running process: load it once when the service starts, then let every job (2D and 3D, every photo) use it. This replaces today's new process per job and per 3D photo (`api.py`, `perception/segmentation.py`) | medium | approved; Claude implements it next session. Simon tells Dias |
| API: accept the frontal photo plus close-up photos in 3D mode (today 3D accepts only a video) | medium | planned |
| Always keep the frontal photo in the 3D capture, even when sampling down to the frame limit, and record which frame it is | small | planned |
| Match tapped 2D holds to 3D holds through the frontal frame | small | planned |
| Calibration for scale and up direction | medium | in design |
| If COLMAP's default Poisson trim (10) leaves an empty mesh, re-mesh with a lower trim (7 worked) | small | later |
| CORS or a same-origin proxy so the browser can call both APIs | small | later |

The frontal photo must never be dropped by frame sampling. The picks reach 3D only through that
photo. If sampling drops it, COLMAP never places its camera and no 3D hold records a box in it.

## Calibration

COLMAP output has no metric scale and no known up direction, and the planner requires both.
Polycam exports are only test data, so this must work for ordinary phone photos.

- **Input assumption.** The climber uploads the frontal photo as an iPhone HEIC. Be defensive: if
  the frontal photo is a JPEG or has no gravity reading, the app asks the climber for the up
  direction (tap two points on something vertical).
- **Up direction.** iPhone photos store the phone's accelerometer reading (the gravity direction)
  in Apple's MakerNote metadata. It was present in all eight 2D test HEIC photos and all thirteen
  frontal HEIC photos, and absent in the two JPEGs. COLMAP knows each registered camera's rotation, so one registered iPhone photo, such
  as the frontal photo, gives the scene's up direction without user input. Fallbacks:
  - the existing estimate from camera poses;
  - the climber taps two points on something vertical in the frontal photo, such as a pillar or a
    hanging rope (`--up-reference`).

  An "up" arrow alone is not enough: it doesn't say how far the phone was tilted back, which
  changes the wall angle. Check that browser uploads keep the HEIC metadata; some convert HEIC to
  JPEG.
- **Scale.** Use a global default bolt-hole (T-nut) spacing, measured once for the gym from the
  Polycam export of wall C (`demo_inputs/wallC_polycam/`, metres, Y up). Confirm it on a second
  wall before treating it as gym-wide. The climber taps two bolt holes in the frontal photo, ideally several gaps
  apart in one row, and the scale follows (`--scale-reference`). Automatic bolt-grid detection can
  replace the taps later.

## Web app screens

1. Upload the frontal photo and the close-up photos.
2. Hold picker over the frontal photo: tap holds, mark the start and finish holds, then tap two
   bolt holes for scale. Add a vertical line only when up can't be found automatically.
3. Progress while 3D and planning run.
4. Result: the route drawn on the frontal photo, with an optional 3D view (`wall.glb`).

## Open risks

- COLMAP registering a far frontal photo together with close-ups is untested. Test it with one
  frontal photo plus 20–40 overlapping close-ups of one route.
- 3D scenes from the test scans hold several hundred "holds" (386 on wallA_1, 754 on wallC),
  likely including duplicates. Picking on the frontal photo sidesteps this.
- Hold types are mostly "unknown" in 3D (60–70%), against 10–20% on upright phone photos. The
  Polycam keyframes used for those runs were stored sideways. On 2026-12-05 they were rotated
  90° clockwise to upright, so rerun before judging.
- `collect_images` searches folders recursively. A 3D run on a wall folder therefore also picks
  up its `frontal_images/` photos, which is what the flow wants when there is one frontal photo.
  With several route photos per wall, pass only the intended frontal photo.
- Runtime on the RTX 4060 laptop: about 100 s per 2D photo, and 40–65 s of SAM 3 per 3D photo,
  until the model is reused.
