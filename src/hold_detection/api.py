"""Serve wall analyses and opt-in replay through the same HTTP contract."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import fcntl
from filecmp import cmp
import json
import logging
import os
from pathlib import Path
from secrets import compare_digest
import shutil
import subprocess
import sys
from threading import BoundedSemaphore
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBearer
from PIL import Image, ImageOps

from .api_contract import (
    AcceptedJob, Health, JobStatus, Mode, PlannerInput, RouteSelection, UPLOAD_ERRORS,
    ValidationErrorResponse, artifact_response, error_response,
)
from .api_examples import analysis_examples
from .capture.images import IMAGE_EXTENSIONS
from .capture.prepare import VIDEO_EXTENSIONS
from .scene.artifacts import SCENE_SCHEMA_VERSION, read_scene, read_single_image_size
from .scene.route_input import build_planner_input


logger = logging.getLogger(__name__)
PREFIX = "/api/v1/analyses"
PRIVATE_FIELDS = {
    "source_image", "mask_path", "image_source", "camera_model", "depth_directory",
    "mesh_path", "glb_path",
}


def write_status(job, mode, status, **fields):
    pending = job / "status.tmp"
    pending.write_text(json.dumps({"id": job.name, "mode": mode, "status": status, **fields}))
    pending.replace(job / "status.json")


def public_scene(value):
    """Keep scene measurements and omit references to server files."""
    if isinstance(value, dict):
        return {key: public_scene(item) for key, item in value.items() if key not in PRIVATE_FIELDS}
    if isinstance(value, list):
        return [public_scene(item) for item in value]
    return value


def wall_file(result, scene):
    declared = scene["wall"].get("glb_path")
    if declared:
        candidate = Path(declared).resolve()
        if candidate.is_relative_to(result.resolve()) and candidate.suffix.lower() == ".glb" and candidate.is_file():
            return candidate
    raise ValueError("Missing or invalid GLB artifact")


def checked_scene(directory, mode):
    scene = read_scene(directory)
    if (scene.get("analysis_mode") != mode or scene.get("schema_version") != SCENE_SCHEMA_VERSION
            or not isinstance(scene.get("wall"), dict) or not isinstance(scene.get("holds"), list)):
        raise ValueError(f"Expected a {mode} scene in schema {SCENE_SCHEMA_VERSION}")
    return scene


def prepared_photo(result):
    # Resolve the JPEG emitted by capture preparation, or the replay copy.
    replay_photo = result / "image.jpg"
    if replay_photo.is_file():
        return replay_photo
    capture = result / "capture"
    frames = json.loads((capture / "capture.json").read_text())["frames"]
    if len(frames) == 1:
        candidate = (capture / frames[0]["path"]).resolve()
        if candidate.is_relative_to(capture.resolve()) and candidate.is_file() and candidate.suffix == ".jpg":
            return candidate
    raise ValueError("Missing prepared JPEG")


def run_analysis(job, media, mode, options, worker_env, slots, replay):
    try:
        write_status(job, mode, "running")
        result = job / "result"
        glb_url = f"{PREFIX}/{job.name}/wall.glb" if mode == "3d" else None
        image = None
        if replay is None:
            command = [sys.executable, "-m", "hold_detection.cli", "analyze-wall", str(media),
                       "--mode", mode, "--output", str(result), *options]
            with (job / "worker.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=worker_env)
            scene = checked_scene(result, mode)
            if mode == "3d":
                wall_file(result, scene)
            else:
                prepared_photo(result)
                width, height = read_single_image_size(result)
                image = {"width": width, "height": height}
        else:
            folder = replay / mode
            scene = checked_scene(folder, mode)
            if mode == "2d":
                photo = folder / "image.jpg"
                if not cmp(photo, media, shallow=False):
                    write_status(job, mode, "failed", error="Replay requires the prepared image.jpg from this saved result.")
                    return
                result.mkdir()
                shutil.copyfile(media, result / "image.jpg")
                with Image.open(media) as source:
                    width, height = ImageOps.exif_transpose(source).size
                image = {"width": width, "height": height}
            else:
                result.mkdir()
                glb = result / "wall.glb"
                shutil.copyfile(folder / "wall.glb", glb)
                scene["wall"]["glb_path"] = str(glb)
                (result / "scene.json").write_text(json.dumps(scene, allow_nan=False))

        exported = public_scene(scene)
        exported["wall"]["glb_path"] = glb_url
        (job / "response.json").write_text(json.dumps({
            "scene": exported, "glb_url": glb_url, "image": image,
            "image_url": f"{PREFIX}/{job.name}/image.jpg" if mode == "2d" else None,
            "result_source": "replay" if replay is not None else "inference",
        }, allow_nan=False))
        write_status(job, mode, "succeeded")
    except Exception:
        logger.exception("Wall analysis %s failed. Details are in %s", job.name, job / "worker.log")
        write_status(job, mode, "failed", error="Wall analysis failed. Contact the demo operator with the job ID.")
    finally:
        slots.release()


def gpu_worker_config():
    sam = os.environ.get("DEMO_SAM_WEIGHTS")
    if not sam or not Path(sam).is_file():
        raise RuntimeError("Set DEMO_SAM_WEIGHTS to an existing SAM 3 checkpoint")

    device = os.environ.get("DEMO_GPU_DEVICE", "0")
    if not device.isascii() or not device.isdecimal():
        raise RuntimeError("DEMO_GPU_DEVICE must be a nonnegative GPU index")
    index = int(device)
    worker_env = os.environ.copy()
    if visible := worker_env.get("CUDA_VISIBLE_DEVICES"):
        devices = visible.split(",")
        if index >= len(devices) or devices[index].strip() in {"", "-1"}:
            raise RuntimeError("DEMO_GPU_DEVICE is outside the visible CUDA devices")
        device = devices[index].strip()
    elif visible == "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES hides all GPUs")
    worker_env["CUDA_VISIBLE_DEVICES"] = device
    options = ["--sam-weights", str(Path(sam).resolve()), "--device", "0",
               "--colmap", os.environ.get("DEMO_COLMAP", "colmap")]
    if type_weights := os.environ.get("DEMO_TYPE_WEIGHTS"):
        if not Path(type_weights).is_file():
            raise RuntimeError("DEMO_TYPE_WEIGHTS must point to an existing checkpoint")
        options += ["--type-weights", str(Path(type_weights).resolve()), "--type-imgsz",
                    os.environ.get("DEMO_TYPE_IMGSZ", "640")]

    return options, worker_env


def create_app():
    root = Path(os.environ.get("DEMO_API_ROOT", "runs/api")).resolve()
    token = os.environ.get("DEMO_API_TOKEN")
    if not token:
        raise RuntimeError("Set DEMO_API_TOKEN before starting the API")
    replay_path = os.environ.get("DEMO_API_REPLAY_ROOT")
    replay = Path(replay_path).resolve(strict=True) if replay_path else None
    replay_modes = set()
    if replay is None:
        options, worker_env = gpu_worker_config()
    else:
        options, worker_env = [], {}
        for mode, artifact in (("2d", "image.jpg"), ("3d", "wall.glb")):
            folder = replay / mode
            if folder.is_dir():
                checked_scene(folder, mode)
                if not (folder / artifact).is_file():
                    raise ValueError(f"Replay {mode} requires {artifact}")
                replay_modes.add(mode)
        if not replay_modes:
            raise ValueError("Replay root requires a 2d or 3d fixture directory")

    max_upload = int(os.environ.get("DEMO_MAX_UPLOAD_MB", "200")) * 1024 * 1024
    max_jobs = int(os.environ.get("DEMO_MAX_PENDING_JOBS", "8"))
    if max_upload <= 0 or max_jobs <= 0:
        raise RuntimeError("Upload size and pending-job limits must be positive")
    slots = BoundedSemaphore(max_jobs)

    @asynccontextmanager
    async def lifespan(app):
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".server.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("An API server already uses this run directory") from error
            for path in root.glob("*/status.json"):
                saved = json.loads(path.read_text())
                if saved["status"] in {"queued", "running"}:
                    write_status(path.parent, saved["mode"], "failed", error="The API restarted during analysis.")
            with ThreadPoolExecutor(max_workers=1) as worker:
                app.state.worker = worker
                yield

    app = FastAPI(
        title="DeMoSearch Wall Analysis API",
        version="1.0.0",
        description=(
            "Submit a wall photo or video, poll the job, and download the prepared JPEG or reconstructed GLB. "
            "The result includes a versioned scene with holds, observations and measured colors. "
            "The planner-input operation prepares a selected scene for an external route planner."
        ),
        openapi_tags=[
            {"name": "Service", "description": "Process health and configured analysis modes."},
            {"name": "Analysis", "description": "Upload media and monitor wall analysis."},
            {"name": "Artifacts", "description": "Download the image or mesh paired with the scene."},
            {"name": "Planner", "description": "Prepare selected holds and endpoints for route planning."},
        ],
        lifespan=lifespan,
    )
    bearer = HTTPBearer(scheme_name="DemoBearer", description="Token issued by the demo API operator.", auto_error=False)
    protected = APIRouter(
        dependencies=[Depends(bearer)],
        responses={401: error_response("Missing or invalid bearer token.")},
    )

    @app.middleware("http")
    async def protect_analyses(request: Request, call_next):
        if request.url.path.startswith(PREFIX):
            supplied = request.headers.get("Authorization", "").encode()
            if not compare_digest(supplied, f"Bearer {token}".encode()):
                return JSONResponse({"detail": "A valid demo token is required"}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
            if request.method == "POST" and request.url.path == PREFIX:
                length = request.headers.get("Content-Length")
                if length is None or not length.isdecimal():
                    return JSONResponse({"detail": "Content-Length is required"}, status_code=411)
                if int(length) > max_upload + 1024 * 1024:
                    return JSONResponse({"detail": "Upload exceeds the configured limit"}, status_code=413)
        return await call_next(request)

    @app.get("/healthz", response_model=Health, tags=["Service"], operation_id="getHealth",
             summary="Check service health",
             description="Reports configured modes and replay/inference mode. This route is public.")
    def health():
        return {"status": "ok", "result_source": "replay" if replay is not None else "inference",
                "modes": sorted(replay_modes) if replay is not None else ["2d", "3d"]}

    @protected.post(
        PREFIX, status_code=202, response_model=AcceptedJob, tags=["Analysis"], operation_id="submitAnalysis",
        summary="Submit a wall capture",
        description="Send multipart form data with one file and mode. Poll the returned status_url.",
        responses=UPLOAD_ERRORS,
    )
    def submit(
        mode: Annotated[Mode, Form(description="2d for a still photo, or 3d for a video.")],
        file: Annotated[UploadFile, File(description="Original filename with extension, such as wall.jpg or wall.mp4.")],
    ):
        if replay is not None and mode not in replay_modes:
            raise HTTPException(503, f"Replay has no saved {mode} result")
        extension = Path(file.filename or "").suffix.lower()
        allowed = IMAGE_EXTENSIONS if mode == "2d" else VIDEO_EXTENSIONS
        if extension not in allowed:
            raise HTTPException(415, "Upload a photo for 2D or a video for 3D")
        if not file.size:
            raise HTTPException(400, "The upload is empty")
        if file.size > max_upload:
            raise HTTPException(413, "Upload exceeds the configured limit")
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "The demo queue is full", headers={"Retry-After": "5"})

        job = root / str(uuid4())
        try:
            job.mkdir()
            media = job / f"input{extension}"
            with media.open("xb") as stream:
                shutil.copyfileobj(file.file, stream)
            write_status(job, mode, "queued")
            app.state.worker.submit(run_analysis, job, media, mode, options, worker_env, slots, replay)
        except Exception:
            slots.release()
            if job.is_dir():
                shutil.rmtree(job)
            raise
        return {"id": job.name, "mode": mode, "status": "queued", "status_url": f"{PREFIX}/{job.name}"}

    def job_status(job_id):
        job = root / str(job_id)
        path = job / "status.json"
        if not path.is_file():
            raise HTTPException(404, "Unknown analysis")
        return job, json.loads(path.read_text())

    @protected.get(
        f"{PREFIX}/{{job_id}}", response_model=JobStatus, response_model_exclude_unset=True,
        tags=["Analysis"], operation_id="getAnalysis", summary="Get analysis status or result",
        description="Poll about once per second. Stop on succeeded or failed.",
        responses={
            200: {"content": {"application/json": {"examples": analysis_examples(PREFIX)}}},
            404: error_response("Unknown job ID."),
        },
    )
    def following(job_id: UUID):
        """
        Return a job's status, plus the scene and artifact links once it has succeeded.

        Unavailable measurements stay null in the returned scene.

        Args:
            job_id (UUID): the analysis job ID.

        Returns:
            dict: the job status record, merged with the saved response when the job succeeded.
        """
        job, status = job_status(job_id)
        if status["status"] == "succeeded":
            status.update(json.loads((job / "response.json").read_text()))
        return status

    @protected.get(
        f"{PREFIX}/{{job_id}}/image.jpg", response_class=FileResponse, tags=["Artifacts"],
        operation_id="downloadPreparedImage", summary="Download the prepared 2D photo",
        description="Use this exact image with scene coordinates and the returned image dimensions.",
        responses=artifact_response("image/jpeg", "Prepared JPEG."),
    )
    def download_photo(job_id: UUID):
        job, status = job_status(job_id)
        if status["mode"] != "2d" or status["status"] != "succeeded":
            raise HTTPException(404, "A completed 2D analysis is required")
        try:
            path = prepared_photo(job / "result")
        except (FileNotFoundError, KeyError, ValueError) as error:
            raise HTTPException(404, "Prepared image is unavailable") from error
        return FileResponse(path, media_type="image/jpeg", filename="image.jpg")

    @protected.post(
        f"{PREFIX}/{{job_id}}/planner-input", response_model=PlannerInput, response_model_exclude_unset=True,
        tags=["Planner"], operation_id="preparePlannerInput", summary="Prepare a scene for the route planner",
        description="Select candidates, starts and finish. The returned scene is input to the external planner.",
        responses={
            404: error_response("Unknown job ID."),
            409: error_response("The job has not completed successfully."),
            422: {"model": ValidationErrorResponse, "description": "Invalid request or hold selection."},
        },
    )
    def planner_input(job_id: UUID, selection: RouteSelection):
        """
        Build the route planner's input scene from a completed analysis and a hold selection.

        Unavailable measurements stay null, so the planner never reads a placeholder as a measurement.

        Args:
            job_id (UUID): the analysis job ID.
            selection (RouteSelection): candidate hold IDs, one or two start IDs and the finish ID.

        Returns:
            dict: the selected scene and the result source ("inference" or "replay").
        """
        job, status = job_status(job_id)
        if status["status"] != "succeeded":
            raise HTTPException(409, "The analysis must complete before preparing planner input")
        response = json.loads((job / "response.json").read_text())
        try:
            scene = build_planner_input(response["scene"], selection.hold_ids,
                                        selection.start_hold_ids, selection.top_hold_id)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {"scene": scene, "result_source": response.get("result_source", "inference")}

    @protected.get(
        f"{PREFIX}/{{job_id}}/wall.glb", response_class=FileResponse, tags=["Artifacts"],
        operation_id="downloadWall", summary="Download the reconstructed 3D wall",
        description="Place hold markers at scene.holds[].position_glb in this asset's coordinates.",
        responses=artifact_response("model/gltf-binary", "Binary glTF wall."),
    )
    def download_wall(job_id: UUID):
        job, status = job_status(job_id)
        if status["mode"] != "3d" or status["status"] != "succeeded":
            raise HTTPException(404, "A completed 3D wall is required")
        result = job / "result"
        scene = read_scene(result)
        try:
            path = wall_file(result, scene)
        except ValueError as error:
            raise HTTPException(404, "Wall artifact is unavailable") from error
        return FileResponse(path, media_type="model/gltf-binary", filename="wall.glb")

    app.include_router(protected)
    return app
