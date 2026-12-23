# DeMoSearch climbing wall perception

DeMoSearch analyzes a selected section of a climbing wall. **2D** takes one photo,
with optional crop. **3D** takes overlapping photos or video and reconstructs the
section with COLMAP. Both modes use SAM 3 for hold masks, optional YOLO26 for hold
types, and measured hold colors. Both export `scene.json` for the downstream graph algorithm.
3D also exports a GLB with hold coordinates and correspondence evidence.

[Open the inference notebook in Colab](https://colab.research.google.com/github/DiasKzStrong/hold_detection/blob/main/notebooks/DeMoSearch_Pipeline.ipynb).
Select a GPU runtime, set `MODE` and the input paths, and provide ready checkpoints.
See [the module map, CLI, and SLURM instructions](docs/wall-pipeline.md).

## How to run the wall API

DeMoSearch has three parts, each in its own repository:

| Part | Repository | Address | Needs |
|---|---|---|---|
| 3D reconstruction and hold detection (the wall API) | [hold_detection](https://github.com/DiasKzStrong/hold_detection) | `http://127.0.0.1:8000` | NVIDIA GPU, Docker |
| Planner | [DeMoSearch-planner](https://github.com/NarezIn/DeMoSearch-planner) | `http://127.0.0.1:8001` | CPU, Python 3.11 or newer |
| Web app | [demosearchapp](https://github.com/m1dev/demosearchapp) | `http://localhost:5173` | Node 20.19+ or 22.12+ |

Needs an NVIDIA GPU and Docker: on Windows, Docker Desktop with the WSL2 backend; on Linux, Docker
with the NVIDIA Container Toolkit. We ran it on a laptop RTX 4060 with 8 GB.

1. Get the code:

   ```bash
   git clone https://github.com/DiasKzStrong/hold_detection.git
   cd hold_detection
   ```

2. Get the SAM 3 checkpoint. It is gated: request access at
   <https://huggingface.co/facebook/sam3>, download `sam3.pt`, and save it as `models/sam3.pt`.
   Optional: save a trained hold-type detector as `models/yolo_hold_cls.pt` (see
   [YOLO26m training](#yolo26m-training)). Without it, the API still runs, but gives no hold types.
3. Create a file named `.env` in the repository root with one line. Choose any token, and use the
   same one as `DEMO_API_TOKEN` in the app's `.env.local`:

   ```text
   DEMO_API_TOKEN=choose-a-token
   ```

4. Build and start it. The first build downloads several GB:

   ```bash
   docker compose up --build -d
   docker compose logs -f api        # wait for "Live GPU ready"; Ctrl+C stops only the log
   ```

5. Open <http://127.0.0.1:8000/healthz> to check that it is running. You can try requests at
   <http://127.0.0.1:8000/docs> with the token, or start the planner and the app next.

### Example: wall C and Blue V5

With the API running, this finds the holds on the photo of our Blue V5 route, then reconstructs its
wall in 3D. Download `demo_inputs/wallC_raw_data/` from
[Google Drive](https://drive.google.com/drive/folders/1PP_QdRUEPK0zoLALmLHmdHpjyGnwLQiK?usp=drive_link) and
put it at the same path in this repository. The commands need Python 3.10 or newer and Bash (Git
Bash on Windows).

1. **2D: find the holds on the frontal photo** (about half a minute once SAM 3 is loaded, which
   takes about 80 s after the start). The command prints the job's ID and saves the photo and
   `scene.json`, the list of holds, in `runs/example_2d/`.

   ```bash
   export DEMO_API_TOKEN=choose-a-token      # the token from .env
   python scripts/smoke_laptop_demo.py 2d demo_inputs/wallC_raw_data/frontal_images/blue_v5.HEIC --output runs/example_2d
   ```

2. **3D: reconstruct the wall** from the close-ups and that photo (6 to 7 minutes on our laptop).
   The answer has the new job's `id`.

   ```bash
   ID_2D=paste-the-2d-job-id
   photos=(); for f in demo_inputs/wallC_raw_data/*.jpg; do photos+=(-F "photos=@$f"); done
   curl -H "Authorization: Bearer $DEMO_API_TOKEN" -F mode=3d -F frontal_analysis_id=$ID_2D \
     "${photos[@]}" http://127.0.0.1:8000/api/v1/analyses
   ```

3. **Get the result.** Repeat the first command until `status` is `succeeded`, then download the
   wall, which any GLB viewer can open.

   ```bash
   ID_3D=paste-the-3d-job-id
   curl -s -H "Authorization: Bearer $DEMO_API_TOKEN" http://127.0.0.1:8000/api/v1/analyses/$ID_3D | head -c 300
   curl -H "Authorization: Bearer $DEMO_API_TOKEN" -o runs/example_wall.glb http://127.0.0.1:8000/api/v1/analyses/$ID_3D/wall.glb
   ```

To pick the route's holds and plan it, use the web app: its README continues this example. The other
walls and routes are in the same Drive folder, and our finished results are in its `runs/` folder.

Stop the API with `docker compose down`; the results stay in the `demo-runs` Docker volume. More detail:
[the Docker demo guide](docs/docker-demo.md).

## Mobile demo API

For the NVIDIA laptop demo, see [start the live API with Docker Compose](docs/docker-demo.md).

Upload a photo or video, poll analysis status, and download the scene and 3D wall.
See the [HTTP API setup and contract](docs/demo-api.md).
For a mobile app or coding agent, start with the [OpenAPI specification](docs/openapi.json)
and [client integration guide](docs/mobile-integration.md).
See the [live laptop demo](docs/laptop-demo.md) for Linux and WSL2 GPU setup.

## Route files for the planner

The DeMoSearch planner plans one route at a time from a route file: a schema 5.0 scene with
only that route's holds, its start holds and its top hold. Pick the holds on a photo, then
write the file (in the Linux environment: WSL or the Docker image):

```bash
uv run holds route-picker runs/wallC --frame frame_00046 --output pick.html   # pick, download selection.json
uv run holds planner-input runs/wallC selection.json --output route.json
# or pick on a 2D analysis of the frontal photo and match its holds to the 3D holds:
uv run holds frontal-planner-input runs/frontal runs/wallC selection.json --output route.json
```

A calibrated 3D export takes its scale from the wall's bolt grid (`--bolt-spacing-m`, 16.94 cm
on the test gym's horizontal rows) and measures each hold's grip features on the mesh: holds
measured there are `geometry_reliable: true`, their incuts are corrected for the photos'
tilt, each gets an opening direction, and the edge depth is capped at the hold's protrusion.
See [picking routes offline](docs/demo-api.md#pick-routes-offline),
[metric scale](docs/wall-pipeline.md#metric-scale-and-review-fields),
[grip features](docs/wall-pipeline.md#grip-features) and
[extract-holds](docs/extract-holds.md).

## Data

The photos and the analysis results are not in this repository (`demo_inputs/`, `runs/` and
`models/` are git-ignored). The data used for the DeMoSearch report are on Google Drive:
[`for-report/hold-detection-data`](https://drive.google.com/drive/folders/1PP_QdRUEPK0zoLALmLHmdHpjyGnwLQiK?usp=drive_link).
In that folder:

* The input folder is `demo_inputs/`: for each wall, its close-up photos and its frontal route
  photos (`<wall>_raw_data/`, with `frontal_images/`).
* The output folder is `runs/`: for each wall, the 3D analysis (`scene.json`,
  `wall_upright.glb`); for each route, the 2D analysis of its frontal photo, the route-picker
  page, the picked holds (`selection.json`) and the planner's route file.
  `runs/wallC_2026-12-21_depthcap/` is the wall C export (with opening directions and the
  edge-depth cap) that the planner's wall C route files come from.

The model checkpoints are not shared there: `uv run holds fetch-models` and
`uv run holds fetch-sam3` download them (SAM 3 is gated), and
[the Docker demo guide](docs/docker-demo.md) lists the files the API expects.

## Comparison experiment

The [YOLO11s and SAM 3 notebook](https://colab.research.google.com/github/DiasKzStrong/hold_detection/blob/main/notebooks/experiments/DeMoSearch_SAM3_Colab.ipynb)
compares models on the same photos, with optional COCO metrics and an offline report.
See the [experiment controls](docs/colab.md), [SAM 3 setup](docs/sam3.md), and
[checkpoint provenance](docs/model-provenance.md).

## YOLO26m training

Train the six-class RGB hold-type detector on a HoldClassificatore YOLO export,
with dataset checks, validation reports and resumable checkpoints. Training runs through
`scripts/train_yolo26.py` or two-A100 NYU Cloud Bursting jobs, separately from the inference notebook.
See [training and HPC instructions](docs/yolo26-training.md).

## Other grip-classifier experiments

The earlier crop-classification experiment supports **ImageNet ResNet18 fine-tuning** and **frozen SigLIP +
linear head**, with labeled YOLO/COCO crop preparation, cached embeddings,
validation-selected checkpoints, restart and test reports. Artifacts plug into
SAM 3 using `--classifier trained --classifier-weights /path/to/best.pt`.

- [Training guide](docs/classifier-training.md)
- [Training notebook in Colab](https://colab.research.google.com/github/DiasKzStrong/hold_detection/blob/main/notebooks/experiments/DeMoSearch_Classifier_Training.ipynb)
- [NYU Cloud Bursting jobs: two A100s](docs/nyu-hpc.md), account `csci_ga_2271-2026fa`,
  partition `c24m170-a100-2`; data preparation and linear-head training use CPU jobs.

Unlabeled gym photos are inference inputs, not supervised training labels.
Full-dataset training and actual NYU multi-GPU jobs have not been executed here.

## Install

Python 3.10–3.13. From this checkout (cloud tasks already have isolated checkouts;
there is no need to create another worktree):

```bash
uv sync --frozen --extra dev
uv run holds fetch-models
```

The lock uses CPU PyTorch wheels on Linux/Windows so inference works without a
GPU or a large CUDA download. macOS uses the PyPI wheels. The checkpoint URLs
are pinned to a Git revision and downloads are checked against SHA-256 hashes.
No Kaggle credentials are required for these inference checkpoints.

If `uv` cannot write its default cache in a cloud machine, prefix its commands
with `UV_CACHE_DIR=/workspace/.cache/uv`.

For GPU development, install the appropriate official PyTorch/torchvision
2.7.1/0.22.1 wheels into `.venv` using `uv pip`; use `.venv/bin/holds` directly
afterward, because another `uv sync` restores the locked CPU environment.

## Legacy prediction and Polycam commands

```bash
uv run holds predict path/to/wall.jpg --output runs/wall-001
uv run holds predict path/to/photos --output runs/batch-001 --device cpu
```

Output directories must be new; existing results are never silently overwritten.
Open the run's `index.html` in a browser to review detections, masks, color-route
groups, and crops. Copy the whole run folder to view it locally. Every run gets
`scene.json`; each frame gets `annotated.jpg`, `routes.jpg`, `holds.json`, and
individual `crops/`. Segmentation runs additionally export lossless masks.
`summary.json` records settings, checkpoint hashes, timings and per-frame counts.
The legacy scene uses the draft schema. Its `physical_holds` list remains
empty for ordinary photos. For a prepared Polycam capture and instance masks, it
contains multi-view RGB-D hold candidates with metric position, size, and
protrusion in the capture coordinate frame. With a complete wall bundle, a
quality-gated registration stage also attempts to match those holds to the GLB;
the status is explicitly `registered`, `rejected`, `failed`, or `not_registered`.
See [the demo guide](docs/demo.md).

Generate a gallery for an older run with `uv run holds gallery runs/<run-name>`.

### Complete wall bundles

The preferred input is one wall directory containing a Polycam raw-data ZIP (or
an already extracted raw-data directory), one GLB, optional OBJ backup, route
photos, and `route_notes.txt`. ZIP filenames do not need a `.zip` suffix.

```bash
uv run holds inspect-wall-bundle /path/to/wallC_overhang_right
uv run holds prepare-wall-bundle /path/to/wallC_overhang_right \
  --output /tmp/wallC-prepared
uv run holds sam3 /tmp/wallC-prepared/capture/keyframes/corrected_images \
  --output runs/wallC-sam3 --classifier none
```

The prepared directory retains the GLB beside `capture/`. When physical holds are
available, the scene builder estimates a rigid capture-to-GLB transform using
PCA-initialized trimmed ICP, reports its residual and inlier ratios, and rejects
weak registration. Accepted matches add GLB position, normal, nearest mesh anchor,
and point-to-mesh distance to every physical hold. Multi-view association uses
sampled 3D mask points, not only 2D box or centroid distance. Color groups are
route candidates, not guaranteed unique routes: the dataset contains two green
routes on wall A.

Grip classification is disabled by default. The old detector labels can still be
requested explicitly for legacy experiments:

```bash
uv run holds predict path/to/wall.jpg --output runs/legacy-types \
  --classifier detector
```

Legacy classification output retains detector labels and optional crop-classifier scores.
Disagreement is flagged for review. Neither model's score is a calibrated
probability of correctness. Predictions below `--min-type-score` (default 0.5)
are reported as `unknown`. Volumes have no grip type. The class vocabulary is
`crimp`, `jug`, `pinch`, `pocket`, `sloper`, and `volume`.

Useful settings:

```bash
# Higher recall, including more false positives:
uv run holds predict wall.jpg --output runs/recall-001 --conf 0.25
# Full-image detection plus overlapping tiles for small holds:
uv run holds predict wall.jpg --output runs/tiles-001 --tile-size 640 --overlap 0.25
```

`--rotate 90` rotates pixels clockwise before inference. All exported boxes and
masks refer to the processed image, not the original camera coordinates.
Rotation is recorded in JSON; there is no automatic EXIF rotation. Do not use
these coordinates with Polycam intrinsics without first accounting for rotation.

## Polycam exports

```bash
uv run holds inspect-polycam /path/to/wallA_1_raw_data.zip
uv run holds prepare-polycam /path/to/wallA_1_raw_data.zip --output data/wallA_1
uv run holds predict data/wallA_1/keyframes/corrected_images \
  --output runs/wallA_1 --device cpu --rotate 90
```

The importer preserves RGB/camera pairs, depth, confidence maps, and mesh metadata.
Point inference at `keyframes/corrected_images`. For RGB-D fusion, use SAM 3 masks
with the prepared capture. The COLMAP workflow accepts overlapping RGB images
or a video through `analyze-wall --mode 3d`.

## Optional SAM 2.1 masks

Install the official implementation at a pinned revision, without a CUDA build
for a CPU machine:

```bash
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-build-isolation \
  'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
curl --fail --location \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
  --output models/sam2.1_hiera_tiny.pt
.venv/bin/holds predict wall.jpg --output runs/sam-001 \
  --sam2-checkpoint models/sam2.1_hiera_tiny.pt
```

Use `.venv/bin/holds` after installing SAM: plain `uv run` can synchronize away
packages not in the base lock. Mask PNGs preserve the entire binary mask,
including holes; mask-derived median RGB is exported separately from route
candidate IDs.
SAM refines boxes; it cannot recover a hold the detector never proposed.

During the initial cloud run, the official checkpoint host returned HTTP 403
even after an escalated connectivity check. The adapter is implemented, but
actual SAM inference has **not** been verified. To run it here, environment
network access must permit `dl.fbaipublicfiles.com`, or provide the official
checkpoint as a local file. Box-only inference works without this dependency.

## Validation and next experiments

```bash
uv run pytest
```

Compare completed runs in a portable HTML/CSV/JSON report:

```bash
uv run --extra dev holds benchmark \
  --run YOLO runs/yolo-test --threshold YOLO 0.35 \
  --run SAM3 runs/sam3-test --threshold SAM3 0.5 \
  --annotations path/to/coco.json --gt-coordinates source \
  --output runs/comparison-test
```

Both runs must cover the same input files and rotation. Omit `--annotations` for
unlabeled diagnostics. Save low-confidence proposals during inference (e.g.
`--conf 0.05`) for AP; sliders cannot restore proposals discarded earlier.
Box AP is class-agnostic; the explicit maxDets=500 differs from standard COCO's 100.

The legacy grip-type research remains available but is not part of the current
route-perception scope. To evaluate its crop CNN on old labels:

```bash
uv run holds evaluate-crops path/to/test_split --output runs/cnn-evaluation.json
```

The split must contain `images/<name>.jpg` and `labels/<name>.txt`. The report
includes a confusion matrix, accuracy and per-class precision/recall/F1. It
does not accept detection-format YOLO box labels as crop class labels.

Tests cover duplicate removal, nested holds on volumes, tile coverage, review
flags, artifact export, rotation, empty predictions, output preservation and
safe Polycam import. Real model inference is checked separately on our exported
RGB frames. Unlabeled predictions do not establish accuracy.

Next: annotate hold masks, volumes, color groups, and non-hold false positives;
split by physical wall/capture session rather than random frames; compare SAM 3
with a trained YOLO segmentation model. Evaluate detection recall and mask AP
before multi-view identity and 3D association. Two green routes on wallA_1
require human review or geometry to distinguish.
