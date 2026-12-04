# Live API demo on an NVIDIA laptop

Use Ubuntu 24.04 x86-64 or Ubuntu under WSL2 on Windows. The launcher uses the
same pinned PyTorch, SAM 3 source and CUDA COLMAP as the Colab workflow.

## Before the meeting

- Charge the laptop and connect its power supply. Have one wall photo and one
  short video with overlapping views ready.
- On Windows, install a current Windows NVIDIA driver and enable Ubuntu 24.04
  with `wsl --install -d Ubuntu-24.04`. Restart Windows if prompted and run
  `nvidia-smi` inside Ubuntu. The Windows driver provides GPU access to WSL2.
  [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)
- Have the authorized `sam3.pt` checkpoint locally, or use a Hugging Face
  account with approved SAM 3 access. Bring `yolo_hold_cls.pt` if the app or
  planner uses grip types. Keep both files outside Git.

Install system dependencies and [uv](https://docs.astral.sh/uv/getting-started/installation/)
before running the launcher. In Ubuntu, run:

```bash
sudo apt update
sudo apt install -y git python3 python3-pip libgl1 libglib2.0-0t64 libxkbcommon0
nvidia-smi
git clone --branch codex/laptop-demo https://github.com/DiasKzStrong/hold_detection.git
cd hold_detection
export PYTHONPATH="$PWD/src"
export DEMO_SAM_WEIGHTS="/absolute/path/to/sam3.pt"
# Optional grip-type model.
# export DEMO_TYPE_WEIGHTS="/absolute/path/to/yolo_hold_cls.pt"
python3 scripts/laptop_demo.py prepare
```

If the checkpoint needs downloading, enter an authorized Hugging Face read
token before `prepare` using `read -rsp 'HF token: ' HF_TOKEN; export HF_TOKEN`.
Unset `HF_TOKEN` after setup. The first run downloads several dependencies
and can take several minutes. Logs appear under `runs/laptop-runtime/logs`.
Use `DEMO_COLMAP` to select an existing CUDA build. The launcher checks for
CUDA and the `patch_match_stereo` command.

## Meeting run

Run the following in Ubuntu from the repo root. Use the same environment and
model variables from setup.

```bash
export PYTHONPATH="$PWD/src"
export DEMO_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
python3 scripts/laptop_demo.py serve
```

Open [Swagger on the laptop](http://127.0.0.1:8000/docs). The app and the
smoke test need the configured API token. In a second Ubuntu terminal, set
the same token and run:

```bash
python3 scripts/smoke_laptop_demo.py 2d /path/to/wall.jpg --output runs/meeting/photo
python3 scripts/smoke_laptop_demo.py 3d /path/to/wall.mp4 --output runs/meeting/video
```

The smoke test uploads to the live API, polls the job, and saves `scene.json`
with its prepared JPEG or GLB. On failure, use the printed job ID to find
`runs/api/<job-id>/worker.log`. In Windows, the browser on the laptop can use
`localhost` for the WSL service.

For a physical phone, start with `serve --host 0.0.0.0`, use the laptop's LAN
address in the app, and check `http://<laptop-lan-ip>:8000/healthz` in the
phone browser first. On Windows 11 with WSL2, mirrored networking and a
port-specific inbound firewall rule may be needed. [WSL networking](https://learn.microsoft.com/en-us/windows/wsl/networking)

## Run the teammate's route planner

The planner reads both version 0.1 and version 5.0. It needs a 3D route in
meters with Y up and one or two start holds. It requires a measured wall
normal, wall angle, footprint, protrusion, height and RGB for each selected
hold. Leave unsupported grip fields null where the planner permits them.
Use the original file from the teammate as the first check.

From the DeMoSearch repo root:

```bash
git clone https://github.com/NarezIn/DeMoSearch-planner.git ../planner
uv venv --python 3.12 ../planner/.venv
uv pip install --python ../planner/.venv/bin/python -r ../planner/requirements.txt
python3 scripts/run_teammate_planner.py /path/to/wallC_bluev5_holds.json \
  --planner ../planner --planner-python ../planner/.venv/bin/python \
  --output runs/meeting/blue-beta --check-only
```

For a new 3D capture, the live API can export a scene in arbitrary units.
Use the completed run's registered undistorted images to identify two pixels
on a measured span on the wall. Save this reference as JSON using the measured
distance in meters. Use the following shape with your own image and pixels.

```json
{"image":"frame_00003.jpg","point_a_px":[320,550],"point_b_px":[320,180],"distance_m":0.5}
```

If automatic orientation is unresolved, save a separate vertical reference
with `image`, `bottom_px` and `top_px` on a physically vertical line. Then use
the same model runtime as the live API to re-export:

```bash
job_id=PASTE_JOB_ID
PYTHONPATH="$PWD/src" runs/laptop-runtime/runtime-py312-cu126-v1/bin/python \
  scripts/calibrate_planner_scene.py "runs/api/$job_id/result" \
  --scale-reference scale-reference.json --up-reference up-reference.json \
  --output runs/meeting/calibrated
```

Omit `--up-reference` when automatic orientation succeeds. Calibration reuses
saved camera poses, depth and masks. It writes a paired `scene.json` and
`wall_upright.glb` to the new directory. Use IDs from this calibrated scene
for `selection.json`, with `hold_ids`, `start_hold_ids` and `top_hold_id`.
Run the planner on the calibrated export:

```bash
PYTHONPATH="$PWD/src" python3 scripts/run_teammate_planner.py \
  runs/meeting/calibrated/scene.json --selection selection.json \
  --planner ../planner --planner-python ../planner/.venv/bin/python \
  --output runs/meeting/planned --check-only
```

Once validation passes, rerun without `--check-only` to write the planner's
`beta.json`. The default meeting budget is 100 search states. Increase
`--budget` if the search reaches the limit. If the server already returned a
metric Y-up scene and `planner-input` populated its role IDs, pass that JSON
response directly without `--selection`. Render move IDs against the scene
paired with the GLB. The calibrated export is separate from the original HTTP
job, which retains its original scene and wall.

See the [planner's route format](https://github.com/NarezIn/DeMoSearch-planner/blob/99e2427/docs/route_format.md),
[mobile integration guide](mobile-integration.md) and
[calibration instructions](wall-pipeline.md#metric-scale-and-review-fields).
