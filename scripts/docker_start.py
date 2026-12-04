"""Check the live inference prerequisites and start the local API."""

import os
from pathlib import Path
import subprocess
import sys


def main():
    env = os.environ.copy()
    if not env.get("DEMO_API_TOKEN"):
        raise SystemExit("Set DEMO_API_TOKEN in .env and restart Compose.")
    if not Path(env["DEMO_SAM_WEIGHTS"]).is_file():
        raise SystemExit("Put the authorized checkpoint at models/sam3.pt and restart Compose.")
    type_weights = Path("/models/yolo_hold_cls.pt")
    if type_weights.is_file():
        env["DEMO_TYPE_WEIGHTS"] = str(type_weights)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in the container. Check Docker GPU support and the NVIDIA driver.")
    gpu = torch.cuda.get_device_name(0)
    colmap = subprocess.run([env["DEMO_COLMAP"], "-h"], capture_output=True, text=True, timeout=20)
    help_text = colmap.stdout + colmap.stderr
    if colmap.returncode or "with CUDA" not in help_text or "patch_match_stereo" not in help_text:
        raise SystemExit(f"CUDA COLMAP is unavailable.\n{help_text[-2000:]}")
    print(f"Live GPU ready: {gpu}; COLMAP CUDA available.", flush=True)
    os.execve(sys.executable, [
        sys.executable, "-m", "uvicorn", "hold_detection.api:create_app", "--factory",
        "--host", "0.0.0.0", "--port", "8000",
    ], env)


if __name__ == "__main__":
    main()
