"""Prepare or serve the live DeMoSearch API on Linux or WSL2 with NVIDIA CUDA."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from hold_detection.notebook_runtime import prepare_colmap, prepare_runtime, run_logged, runtime_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "serve"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.exit(1, "Use 64-bit Linux or Ubuntu in WSL2 for this launcher.\n")
    wsl_lib = Path("/usr/lib/wsl/lib")
    if wsl_lib.is_dir():
        for variable in ("PATH", "LD_LIBRARY_PATH"):
            os.environ[variable] = str(wsl_lib) + (
                os.pathsep + os.environ[variable] if os.environ.get(variable) else ""
            )
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("MPLBACKEND", "Agg")

    project = Path(__file__).resolve().parents[1]
    work = Path(os.environ.get("DEMO_LAPTOP_WORK", project / "runs/laptop-runtime")).expanduser().resolve()
    python = work / "runtime-py312-cu126-v1/bin/python"
    model = Path(os.environ.get("DEMO_SAM_WEIGHTS", project / "models/sam3/sam3.pt")).expanduser().resolve()
    if args.action == "prepare":
        uv = shutil.which("uv")
        smi = shutil.which("nvidia-smi")
        if not uv or not smi:
            parser.exit(1, "Install uv and make nvidia-smi available before preparing the runtime.\n")
        subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
        python = prepare_runtime(work, project, sam3=True, accelerator="cuda")
        run_logged(
            [uv, "pip", "install", "--python", python, "-r", project / "scripts/requirements-api.txt"],
            project, work / "logs/install_api.log",
        )
        if not model.is_file():
            if model.name != "sam3.pt":
                parser.exit(1, "Use sam3.pt as the download filename or provide an existing checkpoint.\n")
            run_logged(
                [python, "-m", "hold_detection.cli", "fetch-sam3", "--output", model.parent],
                project, work / "logs/fetch_sam3.log",
            )

    colmap_override = os.environ.get("DEMO_COLMAP")
    colmap = colmap_override or str(work / "colmap-cuda126/bin/colmap")
    if args.action == "prepare" and not colmap_override:
        colmap = str(prepare_colmap(work, project))
    if not python.is_file() or not model.is_file():
        parser.exit(1, "Missing runtime or SAM 3 checkpoint. Run the prepare command first.\n")
    info = runtime_info(python, project)
    if not info["cuda_available"]:
        parser.exit(1, "PyTorch could not initialize CUDA. Check the NVIDIA driver and nvidia-smi.\n")
    run_logged(
        [python, "-c", "import fastapi, uvicorn, cv2; from sam3.model_builder import build_sam3_image_model"],
        project, work / "logs/api_imports.log",
    )
    probe = work / "logs/colmap_doctor.log"
    run_logged([colmap, "-h"], project, probe)
    help_text = probe.read_text(errors="replace")
    if not re.search(r"\bwith CUDA\b", help_text) or "patch_match_stereo" not in help_text:
        parser.exit(1, f"COLMAP did not report CUDA dense stereo. See {probe}.\n")
    print(json.dumps({"gpu": info["gpu"], "torch": info["torch"], "cuda": info["cuda"], "colmap": colmap}), flush=True)
    if args.action != "serve":
        return

    if not os.environ.get("DEMO_API_TOKEN"):
        parser.exit(1, "Set DEMO_API_TOKEN before starting the API.\n")
    if os.environ.get("DEMO_API_REPLAY_ROOT"):
        parser.exit(1, "Unset DEMO_API_REPLAY_ROOT to start live GPU inference.\n")
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(project / "src"),
        "DEMO_SAM_WEIGHTS": str(model),
        "DEMO_COLMAP": colmap,
    })
    os.chdir(project)
    os.execve(python, [
        str(python), "-m", "uvicorn", "hold_detection.api:create_app", "--factory",
        "--host", args.host, "--port", str(args.port),
    ], env)


if __name__ == "__main__":
    main()
