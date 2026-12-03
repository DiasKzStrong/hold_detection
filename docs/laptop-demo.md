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

## Check the teammate’s route planner

1. First run the planner on its existing Blue V5 `scene.json`. Record its entry
   point and whether it checks `schema_version`, `units` and `up_axis`.
2. Submit a real 3D run. In Swagger, use `preparePlannerInput` with the selected
   hold IDs and explicit start and finish. Save the returned `scene` object as
   `planner-scene.json` and pass it to the same planner entry point.
3. Compare route hold IDs with the source scene before rendering. The API
   returns a scene with the same core field names as the Blue V5 example.
   Current scenes use schema 5.0. Blue V5 uses 0.1, meters and Y-up. Fresh 3D
   scenes use arbitrary units without calibration and can have an unresolved
   up axis. A planner that requires physical reach distances needs calibrated
   inputs, so verify the units before running it on a new capture.

The smoke test accepts `--selection selection.json` to call the planner-input
operation with real IDs and save the returned scene. Add
`--reference /path/to/wallC_bluev5_holds.json` to report missing fields and
differences in schema version, units and up axis. See the
[API contract](openapi.json), [mobile integration guide](mobile-integration.md)
and [calibration instructions](wall-pipeline.md#metric-scale-and-review-fields).
