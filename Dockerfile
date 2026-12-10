# syntax=docker/dockerfile:1
FROM ubuntu:24.04

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    QT_QPA_PLATFORM=offscreen \
    MPLBACKEND=Agg \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git python3 python3-pip libgl1 libglib2.0-0t64 libgomp1 libxkbcommon0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Copy only the installer helper before the slow dependency step, so that code
# edits under src/ reuse the cached install layer instead of reinstalling it.
COPY src/hold_detection/__init__.py src/hold_detection/notebook_runtime.py /app/src/hold_detection/
COPY scripts/requirements-api.txt /app/scripts/requirements-api.txt

RUN python3 - <<'PY'
from pathlib import Path
from shutil import rmtree

from hold_detection.notebook_runtime import _uv, prepare_colmap, prepare_runtime, run_logged

project = Path("/app")
work = Path("/opt/demosearch")
python = prepare_runtime(work, project, sam3=True, accelerator="cuda", verify_cuda=False)
uv = _uv(work, project)
run_logged(
    [uv, "pip", "install", "--python", python, "-r", project / "scripts/requirements-api.txt"],
    project, work / "logs/install_api.log", extra_env={"UV_CACHE_DIR": str(work / "cache/uv")},
)
prepare_colmap(work, project, verify_gpu=False)
for directory in ("cache", "colmap-cache", "bootstrap-tools"):
    rmtree(work / directory, ignore_errors=True)
PY

# Application code changes most often, so it is copied after the dependencies.
COPY src/ /app/src/
COPY scripts/docker_start.py /app/scripts/docker_start.py
# Bolt spacing for horizontal-row grids: the planner's (DeMoSearch-planner, holds.bolt_grid_spacing_m),
# so the planner doesn't rescale our scenes. See docs/wall-pipeline.md.
ENV PATH=/opt/demosearch/runtime-py312-cu126-v1/bin:$PATH \
    DEMO_COLMAP=/opt/demosearch/colmap-cuda126/bin/colmap \
    DEMO_API_ROOT=/runs \
    DEMO_SAM_WEIGHTS=/models/sam3.pt \
    HOLD_SAM3_SERVER=/runs/.sam3 \
    DEMO_BOLT_SPACING_M=0.1694 \
    DEMO_DIAGONAL_BOLT_SPACING_M=0.165
EXPOSE 8000
CMD ["python", "/app/scripts/docker_start.py"]
