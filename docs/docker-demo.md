# Start DeMoSearch with Docker Compose

On Windows with an NVIDIA GPU, use Docker Desktop with its WSL2 backend and
a current NVIDIA Windows driver. On Linux, configure the NVIDIA Container
Toolkit for Docker. [Docker GPU setup](https://docs.docker.com/desktop/features/gpu/)
· [Linux GPU setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

1. Clone or update the repository's `main` branch.
2. Put the authorized SAM 3 checkpoint at `models/sam3.pt`. Put
   `models/yolo_hold_cls.pt` beside it if the demo needs grip classification.
3. Create a file called `.env` in the repository root with
   `DEMO_API_TOKEN=<demo-token>`. Use a randomly generated token. For
   PowerShell in a fresh checkout:

   ```powershell
   Set-Content -Encoding ascii -Path .env -Value ("DEMO_API_TOKEN=" + [guid]::NewGuid().ToString("N"))
   ```

4. From the repository root, run:

   ```sh
   docker compose up --build
   ```

The first build installs the pinned CUDA Python runtime, SAM 3 code and CUDA
COLMAP. Build before the meeting, then reuse the image with `docker compose up`.
Weights remain on the host and results persist in the `demo-runs` Docker volume.
After editing code under `src/`, run `docker compose up --build` again. Docker
reuses the installed dependencies and only copies the new code. Changes to
`src/hold_detection/notebook_runtime.py`, `scripts/requirements-api.txt` or the
dependency step in the `Dockerfile` reinstall the runtime.

The API starts a SAM 3 server that loads the model once, about 80 s after startup, and keeps
it on the GPU (about 3.4 GB) for every job. Jobs submitted earlier wait for it. Its log and
state are in `/runs/.sam3/`. A CLI run started with `docker compose exec api` uses the same
server, because the image sets `HOLD_SAM3_SERVER=/runs/.sam3`.

After the logs show the GPU and CUDA COLMAP, open
[Swagger](http://127.0.0.1:8000/docs), authorize with the token from `.env`, and
submit a photo in 2D mode or a short video in 3D mode. Use `/healthz` to confirm
the service is serving live inference. See the [mobile guide](mobile-integration.md)
for polling and retrieving results.

The default port binding is local to the laptop. For a physical phone on the
same trusted network, set `DEMO_BIND_ADDRESS=0.0.0.0` in `.env`, restart Compose,
and configure the app with the laptop's LAN address and the token. To save the
result files to the laptop, use the API download links or copy a job directory:

```sh
docker compose cp api:/runs/JOB_ID ./demo-job
```
