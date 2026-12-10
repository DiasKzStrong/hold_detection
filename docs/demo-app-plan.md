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
5. **Calibrate.** The 3D job gives the scene metre scale and an up direction by itself (see
   [Calibration](#calibration)).
6. **Link the picks to 3D and build the planner input.** Send the tapped **2D** hold IDs to
   `POST /api/v1/analyses/{3d id}/frontal-planner-input` (`hold_ids`, `start_hold_ids`,
   `top_hold_id`). The server matches each one to a 3D hold through the frontal frame: by box
   overlap after a per-axis alignment (3D observations use the undistorted image), else by
   projecting the 3D holds into the frontal camera. It returns the planner scene with only the
   matched holds, under their 3D IDs, plus the 2D-to-3D `hold_map`. The older
   `POST /api/v1/analyses/{id}/planner-input` takes 3D hold IDs and remains for offline tests.
7. **Plan.** Send that scene to the planner API (`POST /plans`, then poll `GET /plans/{plan_id}`).
   Draw the returned route on the frontal photo through `hold_map`.

## Changes in hold-detection

| Change | Size | Status |
|---|---|---|
| Set the default photo/video frame limit to 49: 48 close-ups plus the frontal photo (`DEFAULT_MAX_FRAMES` in `capture/prepare.py`, used by `analyze_wall`, the CLI and SLURM; notebook, docs). 80 was tried first, but COLMAP aborts once 50 or more photos register (see below) | small | **done** (2026-12-06) |
| Make COLMAP bundle adjustment work with 50 or more photos (run COLMAP's stages separately with CPU bundle adjustment) | small–medium | later, if more than 49 photos are needed |
| Keep SAM 3 loaded in one long-running process: load it once when the service starts, then let every job (2D and 3D, every photo) use it. This replaces today's new process per job and per 3D photo (`api.py`, `perception/segmentation.py`, `perception/sam3_server.py`) | medium | **done**. Simon tells Dias |
| API: accept the frontal photo plus close-up photos in 3D mode (`photos` parts plus `frontal_analysis_id`; video still works) | medium | **done** (2026-12-07) |
| Always keep the frontal photo in the 3D capture, even when sampling down to the frame limit, and record which frame it is (`--frontal-photo`, scene `frontal_frame_id` and `frontal_camera`) | small | **done** |
| Match tapped 2D holds to 3D holds through the frontal frame (`scene/frontal_match.py`, `POST …/frontal-planner-input`): box overlap after a per-axis alignment, then projection into the frontal camera | small | **done**. Wall C through the API: 116 of 119 frontal holds matched |
| Offline route picker for planner tests (`route-picker`, `planner-input`, `frontal-planner-input` CLI commands) | small | **done** |
| Bolt-tap and vertical-line fallbacks (`bolts_px`, `bolt_gaps`, `vertical_px`) | medium | optional, later; needs a re-export with the new scale or up, so likely a separate calibration job |
| Stop merging neighbouring holds of different colours. On wall C a yellow and a green foot chip became one hold (`hold_3229e98d3e4c`, picked in both the yellow_v3 and green_v1 routes): their colours differ by 19–28, under the Lab limit of 30 in `fuse_holds`. Fix: for clearly coloured holds (chroma ≥ 15), also require a hue difference under 20°, and compare with the group's average colour instead of its first photo, so the result no longer depends on which photo comes first. Grey, black and white holds have no reliable hue and keep the Lab rule | small | planned. Don't just lower the Lab limit: one hold's photos differ by 12 typically and 25 for the worst 10% (light, exposure, chalk), so a limit of 20 would split 96 of wall C's 440 multi-view holds into duplicates, and 15 would split 163. The hue rule affects 17 holds on wall C and 1 of 179 on wall A (one hold's photos differ by 6–8° of hue; these two chips by about 25°). Same-colour neighbours still merge, because their 3D points overlap within 4 cm |
| Calibration for scale and up direction | medium | **done**: up from the photos' gravity reading, scale from the bolt-hole grid (`DEMO_BOLT_SPACING_M=0.1694` for horizontal rows, the planner's value, `DEMO_DIAGONAL_BOLT_SPACING_M=0.165` for diagonal grids, set in the Dockerfile). No tape measurement; see below |
| If COLMAP's default Poisson trim (10) leaves an empty mesh, re-mesh with a lower trim (7 worked) | small | **done** (2026-12-07): `reconstruct_wall` re-meshes with trim 7 when the mesh has fewer than 0.2 faces per fused point. Wall A: 96–1,250 faces → about 2 million, heights match the Polycam scan within about 15 cm. Wall C (1.9 faces per point) is not re-meshed, checked with a fresh API run |
| Speed up scene export without changing its output: skip hold groups whose bounding box is out of reach, build each KD-tree once, and lift masks inside their bounding box (`scene/export.py`, `reconstruction/colmap.py`) | small | **done**. Wall C: 6.7 → 1.5 minutes, identical `scene.json` |
| Move `extract_holds.py` from DeMoSearch-mesh-processing into this repository (`scene/extract_holds.py`, its tests, `docs/extract-holds.md`) | small | **done** |
| Grip-surface features from our own reconstruction: select each hold's faces of the COLMAP mesh (no files, no Blender), then run the `extract_holds` feature code and fill `facing`, `slope_deg`, `incut_angle_deg`, `edge_depth_m`, `grip_area_m2`, `two_hands` and the wall normal (`scene/grip_features.py`) | medium | **done** (2026-12-07). Measured for holds on the mesh only; values not yet validated, see [extract-holds.md](extract-holds.md#using-it-on-this-pipelines-reconstructions) |
| SAM 3 also looks at the frontal photo in overlapping 1000 px tiles, in 2D and as the 3D job's frontal frame, and adds the holds that only the tiles find. The whole photo's holds keep their numbers (`perception/sam3_backend.py`, `perception/segmentation.py`, `perception/sam3_server.py`; see [wall-pipeline.md](wall-pipeline.md)) | small | **done** (2026-12-08). Wall C: the whole photo missed 1 of 9 blue and 3 of 13 yellow route holds; with tiles all 22 are found. Blue goes from 119 to 199 holds and yellow from 113 to 183. SAM 3 takes about 3 s on the photo instead of 2 s |
| Add CORS to both APIs | small | optional, later. Until then the web app proxies both APIs from its own origin, which needs no change here (see [web-app-spec.md](web-app-spec.md#architecture)) |

The frontal photo must never be dropped by frame sampling. The picks reach 3D only through that
photo. If sampling drops it, COLMAP never places its camera and no 3D hold records a box in it.

COLMAP 3.13's `automatic_reconstructor --use_gpu 1` also runs bundle adjustment on the GPU once
50 or more images are registered. The Ceres library in the image was built without CUDA, so
COLMAP aborts (`Can't use DENSE_SCHUR with dense_linear_algebra_library_type = CUDA`). A wall C
run with 60 photos hit this on 2026-12-06; the same photos capped at 49 worked. The old default
of 48 stayed below the limit. Fixes: cap at 49, or run COLMAP's stages separately with GPU
bundle adjustment off, which also allows the lower Poisson trim for the empty-mesh problem.

The web app's contract is in [web-app-spec.md](web-app-spec.md).

## Calibration

COLMAP output has no metric scale and no known up direction, and the planner requires both.
Polycam exports are only test data, so this must work for ordinary phone photos.

- **Input assumption.** The frontal photo comes from an iPhone and carries its gravity reading.
  An iPhone browser upload arrives as a JPEG, not HEIC, but keeps the reading (tested
  2026-12-06, iOS 18.6.2), so read it from JPEG and HEIC alike and decide by its presence, not by
  the format. Without a reading (Android, edited or exported photos), the up direction comes
  from the camera poses, a few degrees off; letting the climber tap a vertical line instead is
  an optional later todo.
- **Up direction.** iPhone photos store the phone's accelerometer reading (the gravity direction)
  in Apple's MakerNote metadata. It was present in all eight 2D test HEIC photos and all thirteen
  frontal HEIC photos, and absent in the two JPEGs. COLMAP knows each registered camera's rotation, so one registered iPhone photo, such
  as the frontal photo, gives the scene's up direction without user input. Fallbacks:
  - the existing estimate from camera poses;
  - optional, later in the app: the climber taps two points on something vertical in the frontal
    photo, such as a pillar or a hanging rope (the export CLI already takes this as `--up-reference`).

  An "up" arrow alone is not enough: it doesn't say how far the phone was tilted back, which
  changes the wall angle. The phone's tilt is in the gravity reading, which survives the iPhone's
  conversion to JPEG on upload.
- **Scale.** Measured automatically from the wall's bolt-hole (T-nut) grid, with one spacing for
  the gym (`--bolt-spacing-m`; see [wall-pipeline.md](wall-pipeline.md#metric-scale-and-review-fields)).
  Two bolt taps by the climber, when no grid is found, are an optional later fallback.

**Built and checked on 2026-12-06** (new 3D runs: wall C with 46 keyframes and its 3 frontal
photos, wall A with 38 keyframes and 2 frontal photos):

- Up from gravity: the frontal photos of one wall agree within 0.5–1 degree, a portrait and a
  landscape photo included. On wall C the crash-mat floor is level within 1–2 degrees of it;
  the estimate from camera poses is 5–6 degrees off.
- Bolt grid: wall C has a square grid with horizontal rows, wall A a diamond grid (staggered
  rows). The detector finds both, in about 5 s per wall. Along the two grid directions the
  spacings agree within 0.6%.
- Spacing, from aligning reconstructions with the metric Polycam scans: wall C 14.5–15.8 cm
  over three alignments (its scan has the holds cut out and aligns to only 3–4%), so the
  expected 15.24 cm was used; wall A 16.5–16.6 cm (its raw scan aligns well). The user checked
  every wall: there are only these two grid types. Since 2026-12-08, at the user's request, wall C
  uses the planner's 16.94 cm, so the planner no longer rescales our scenes (it had scaled them
  by 1.112). Docker sets `DEMO_BOLT_SPACING_M=0.1694` and `DEMO_DIAGONAL_BOLT_SPACING_M=0.165`.
  No tape measurement exists.
- Wall A's raw Polycam scan is tilted about 5 degrees from gravity; our gravity-levelled floor
  agrees with the scan's floor, not with its Y axis.
- Wall A's Poisson mesh is nearly empty (the known trim problem), so its `wall_bottom_height`
  and heights above the floor are wrong until the mesh is fixed.
- Hold sizes were far too large (wall C median 3.9 m). About one hold mask in ten also covers
  pixels that see the wall or room far behind, and a few masks have no consistent depth at all;
  far-away holds were lifted 1–2 m deep. Fixed in `lift_mask` (drop depths far from the
  median, cap the depth band at the mask's width, skip inconsistent masks) and with 2–98%
  quantile extents: wall C median 0.25 m, wall A 0.16 m.

## Web app screens

1. Upload the frontal photo and the close-up photos.
2. Hold picker over the frontal photo: tap holds, mark the start and finish holds. Optional,
   later: tap two bolt holes when no bolt grid was found, and add a vertical line when the photo
   has no gravity reading.
3. Progress while 3D and planning run.
4. Result: the route drawn on the frontal photo, with an optional 3D view (`wall.glb`).

## Open risks

- A far frontal photo registers together with close-ups, at least on wall C. On 2026-12-06,
  48 upright wall C keyframes plus the iPhone frontal photo `blue_v5.HEIC` all registered in one
  component (49 of 49). 114 3D holds had an observation in the frontal frame, 110 of them with a
  3D position. The run took 10.5 minutes: COLMAP 2.5, SAM 3 about 1, and scene export 6.7. Scene
  export (lifting and fusing 4,552 observations) is now the slowest step.
- 3D scenes from the test scans hold several hundred "holds" (386 on wallA_1, 754 on wallC),
  likely including duplicates. Picking on the frontal photo sidesteps this.
- Hold types are mostly "unknown" in 3D (60–70%), against 10–20% on upright phone photos. The
  Polycam keyframes used for those runs were stored sideways. On 2026-12-05 they were rotated
  90° clockwise to upright, so rerun before judging.
- `collect_images` searches folders recursively. A 3D run on a wall folder therefore also picks
  up its `frontal_images/` photos, which is what the flow wants when there is one frontal photo.
  With several route photos per wall, pass only the intended frontal photo.
- Runtime on the RTX 4060 laptop with the SAM 3 server (2026-12-06): about 26 s per 2D photo
  (was about 100 s), and about 1.3 s of SAM 3 per 3D photo (was 40–65 s). The server needs
  about 80 s to load after the API starts.
- GPU memory is tight: SAM 3 stays loaded (about 3.4 GB), and the laptop peaked at 7.8 of 8 GB
  during a 3D run, with desktop apps holding about 2 GB. Close GPU-heavy apps during the demo.
