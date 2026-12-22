# Grip features from a marked wall GLB

`hold_detection.scene.extract_holds` measures each hold's position and grip-surface features from
a GLB in which the wall and every hold are separate mesh objects, such as a Polycam scan whose
route holds were cut out in Blender. It came from the DeMoSearch-mesh-processing repository on
2026-12-06 and replaces it. The full list of options and output fields is in the module docstring.

```bash
uv run python -m hold_detection.scene.extract_holds route.glb --out route_holds.json
uv run python -m hold_detection.scene.extract_holds wallC_overhang_right_yellow_marked.glb \
  --holds yellow --out wallC_yellow_holds.json --plot-out wallC_yellow.png
```

It writes route schema 0.1, which the planner reads. Unlike scene export, it measures `facing`,
`slope_deg`, `incut_angle_deg`, `edge_depth_m`, `grip_area_m2` and `two_hands` from the hold's mesh.

## How it works

- Every `Params` field is also a `--kebab-case` flag (`build_parser`). Add new thresholds there and
  document them in the module docstring.
- The wall is `--wall`, else the object whose name contains "wall", else the largest mesh. All
  other objects are holds, or only those whose name matches the `--holds` pattern. Unselected holds
  are not written but still mask the wall faces they cover. Without `--holds`, a warning appears
  when the names look like several routes.
- Per hold: weld vertices, make the winding consistent per connected part, fit a local wall plane
  with RANSAC on nearby wall faces, then measure every feature in that plane's frame. Wall faces
  within `--exclude-margin` of any hold are ignored, because holds duplicated in Blender stay
  inside the wall mesh.
- Plane orientation is the subtle part. Candidate planes are oriented by the scan's face normals,
  which face the scanner and so the room, and rejected if the hold sits behind them. If most holds
  conflict with the scan normals, the wall winding is treated as inverted and everything reruns.
- `tests/synthetic_wall.py` builds a GLB with known answers: a −10°/−15° overhang, a floor, other
  routes' holds, duplicated holds, node transforms including a rotation, flipped faces, texture,
  vertex or no colour, and an optional second marked route. Extend it when adding features.

## Wall C data notes

- The marked GLBs were `wallC_overhang_right_blue_marked.glb` (wall `Mesh_0` plus the blue holds)
  and `wallC_overhang_right_yellow_marked.glb` (the same wall renamed `wallC`, the holds
  `yellow_v3_holds.001`–`.013` and the blue holds). Process the second one with `--holds yellow`
  or `--holds blue`.
- glTF is Y-up. The wall bottom is near 0 on Y (0.5th percentile −0.022 m, raw minimum −0.058 m
  from scan noise).
- The LiDAR scan has almost no upward-facing surface on overhang holds, because the phone was below
  them, so most of those holds get `no_grip_surface`.

## Using it on this pipeline's reconstructions

3D scene export runs this module's `hold_features` on every located hold of a calibrated scene
(metres and up known), in `scene/grip_features.py`. No mesh is cut by hand or written to a file:
a hold's faces are the faces of the reconstructed wall mesh within 1.5 cm of the points lifted
from its masks, keeping the largest connected piece. The rest of the mesh is the wall. Wall faces
are thinned at random to about 9,000 per square metre, the density of the Polycam scan the module
was tuned on, for the plane fits only; this makes them about 6 times faster. Holds run in up to 8
forked processes, each with its own random generator. Wall C: 321 holds in about 30 s.

What is written to the scene:

- `facing`, `grip_area_m2`, `slope_deg`, `incut_angle_deg`, `edge_depth_m`, `two_hands`,
  `n_faces`, `surface_area_m2`, `wall_like_area_frac`, `plane_inliers`, and the module's flags.
  `grip_measurement` records the method and the number of mesh faces. Since 2026-12-08 a measured
  hold also gets `geometry_reliable: true`, so the planner uses these values instead of its
  defaults; unmeasured holds stay `false`. The values are not validated (see the limits below): on
  the 22 holds of the yellow and blue wall C routes every incut was negative (−20 to −49 degrees),
  most edge depths exceeded the hold's protrusion, and 19 had `two_hands`. The planner's defaults
  were worse for the demo (they treat every hold as facing up), so the user picks demo routes on
  which the measured values work.
- Since 2026-12-10 the measured incuts are corrected for camera tilt (`correct_incut_for_camera_tilt`).
  The photos look up at the holds and rarely see their tops, so the mesh rounds the tops off and
  every hold comes out sloping: on 3D job bfa5caf1 of wall C (197 measured holds),
  incut = −37.3° − 0.0675 × tilt, where tilt is the mean upward tilt of the photos that saw the
  hold. The correction fits this trend again on each scene (at least 30 measured holds, else the
  wall C fit) and removes it, so the average hold is flat, capped at +30°. `facing` and
  `slope_deg` turn to match; `grip_measurement` keeps `measured_incut_angle_deg` and
  `camera_tilt_deg`, and the scene keeps the fit in `incut_tilt_correction`. On the app's Blue V5
  scene (3D job 25e993ec, fit −36.1° − 0.094 × tilt over 182 holds) the planner went from "no
  feasible start position" to a 5-move beta.
- Since 2026-12-21 (`choose_opening_directions`, uncommitted on branch `simon` when written) a
  hold opens up unless the mesh shows strong evidence of a lip facing right, down or left. The
  grip surface above is the part of the hold facing within 60° of up, so it can never be sideways
  or underneath, and every undercling and sidepull came out facing up. `hold_features` now also
  measures, for each of up, right, down and left as the climber sees them, the hold's steep area
  facing that way along the wall (faces more than 60° from the wall normal, within 45° of the
  direction) and, for right, down and left, a grip surface measured like the upward one.
  - The evidence: on wall C (export of 2026-12-21, 324 measured holds) the direction a hold seems
    to face follows where the photos stood. (L − R)/(L + R) of the steep areas against the photos'
    pan (from the hold's left = +) gave r = 0.51, and (D − U)/(D + U) against their tilt (from
    below = +) r = 0.55. The trend is fitted on each scene (at least 30 holds, else the wall C
    fit) and taken out. A hold opens toward a direction when there its steep area is at least
    10 cm², at least 3 times its steep area facing up, and its corrected asymmetry is at least
    0.5; when several pass, the largest asymmetry wins. A hold with no upward grip surface keeps
    its defaults.
  - These thresholds were set on the 9 holds of Blue V5, whose directions the climber gave
    (holds 3 and 4 underclings, 7 opening left, the rest up). They find 4 (down) and 7 (left),
    miss 3, and keep the other 6 up; foot hold 2, which looks left-facing on the mesh, stays up
    only because its upward area is large. Nothing else was checked against ground truth. On
    wall C 21 of 324 measured holds open another way (5 right, 7 down, 9 left). Small holds
    (7 × 6 cm) have 1–15 cm² of steep surface, too little to judge, so they stay up.
  - The side and down grip surfaces come out as sloping as the upward ones (mean incut over wall C:
    −41° right, −39° down, −39° left, against −38° up), so the scene's mean for that direction is
    taken out, as the tilt correction does for up, capped at +30°; `grip_measurement` keeps
    `measured_incut_angle_deg`. Their edge depths are not corrected.
  - A hold that opens another way gets `opening_direction` and that direction's `facing`,
    `slope_deg`, `incut_angle_deg` (toward the direction; see the planner's
    `docs/route_format.md`), `edge_depth_m` and `grip_area_m2`; the upward values move to
    `grip_measurement.up_surface`. Holds that open up are not changed and keep
    `opening_direction: "unknown"`. Every measured hold gets the evidence in
    `grip_measurement.opening_direction`, and the scene the fit in `opening_direction_fit`.
  - A direction a person set in the annotations (`opening_direction` up, right, down or left) is
    used as given and measured on the mesh; if no surface faces that way, the grip fields become
    `null` with the flag `no_grip_surface_in_opening_direction`.
- Since 2026-12-21 (`cap_edge_depth_at_protrusion`, uncommitted on branch `simon` when written)
  the edge depth is capped at the hold's `protrusion_m`, after the opening direction is chosen. The
  mesh rounds each hold into a blob, so the grip surface reaches from the wall to the blob's
  front, and most measured depths exceeded the protrusion: Blue V5's small 12 × 8 cm crimp
  measured 37 mm deep against 2.2 cm of protrusion, and the planner's A star then caught a 1.9 m
  double dyno on it. A lip can't be deeper than the hold sticks out. A capped hold keeps
  `measured_edge_depth_m` in `grip_measurement`, and the scene counts them in `edge_depth_cap`.
  The cap only rules out impossible depths; depths below it are not checked.
- `wall_normal`, `wall_angle_deg` and `wall_kind`, when the plane fit worked. Against this module
  on the Polycam scan of wall C (10 yellow holds), the mesh plane's angle was off by about 3
  degrees on average, the masks' estimate by about 8.
- Not `protrusion_m` or `footprint_m`: the masks' estimates are kept. Their protrusion was closer to
  the Polycam values (1.7 cm against 2.5 cm mean error).

Limits, as of 2026-12-07:

- Only holds on the reconstructed mesh are measured: on wall C 321 of 603 located holds, on wall A
  201 of 234. The rest are mostly on other walls in the background, but some are at the poorly
  covered edges of the wall, where Poisson trimmed the mesh. They keep the flag
  `grip_surface_metrics_unavailable`, and the planner uses its defaults for them.
- A hold with no wall mesh around it is skipped with the flag `no_wall_nearby`, and keeps
  `grip_surface_metrics_unavailable`. This happens to holds on a neighbouring wall in the
  background of a few close-ups: COLMAP sometimes rebuilds such a hold as a small island of mesh
  without its wall. In the blue wall C job 734f33e2 (2026-12-08) one hold of 748 was such an
  island, 2.2 m from the wall; before the skip it failed the whole job. These holds are not in the
  frontal photo, so climbers cannot pick them.
- The grip values disagree with the Polycam ones on the comparable holds: our slope is about 20
  degrees lower and our edge depth several centimetres larger. Neither is ground truth: the
  Polycam holds were cut by hand from a coarser scan, and the matched holds are 3 to 12 cm apart
  after alignment. Check them on a few holds before relying on them.
- Like the LiDAR scans, photos from below miss the tops of high overhang holds.
