"""Serve wall analyses and opt-in replay through the same HTTP contract."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import fcntl
from filecmp import cmp
import json
import logging
import math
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
    AcceptedJob, FrontalPlannerInput, Health, JobStatus, Mode, PlannerInput, RouteSelection, UPLOAD_ERRORS,
    ValidationErrorResponse, artifact_response, error_response,
)
from .api_examples import analysis_examples
from .capture.images import IMAGE_EXTENSIONS
from .capture.prepare import VIDEO_EXTENSIONS
from .perception.sam3_server import SERVER_ENV
from .scene.artifacts import SCENE_SCHEMA_VERSION, read_scene, read_single_image_size
from .scene.frontal_match import frontal_planner_input
from .scene.route_input import build_planner_input


logger = logging.getLogger(__name__)
PREFIX = "/api/v1/analyses"
PRIVATE_FIELDS = {
    "source_image", "mask_path", "image_source", "camera_model", "depth_directory",
    "mesh_path", "glb_path",
}
# The frontal photo's name inside a 3D job's photo folder; the close-ups are named photo_NNN.
FRONTAL_NAME = "frontal"


def write_status(job, mode, status, **fields):
    """
    Write a job's status record atomically.

    Args:
        job (Path): the job folder.
        mode (str): "2d" or "3d".
        status (str): "queued", "running", "succeeded" or "failed".
        **fields: extra fields, such as "error".

    Returns:
        None
    """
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


def photo_has_gravity(result):
    """
    Say whether a 2D analysis's photo carried the phone's gravity reading.

    Args:
        result (Path): the analysis result folder, with capture/capture.json.

    Returns:
        bool: True when the prepared frame recorded a gravity reading.
    """
    frames = json.loads((result / "capture" / "capture.json").read_text())["frames"]
    return bool(frames) and frames[0].get("gravity_camera") is not None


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


def run_analysis(job, media, mode, options, worker_env, slots, replay, frontal_analysis_id=None):
    """
    Run one analysis job in the worker thread and record its result.

    Args:
        job (Path): the job folder.
        media (Path): the uploaded photo or video, or the folder of a 3D photo set.
        mode (str): "2d" or "3d".
        options (list[str]): extra analyze-wall options.
        worker_env (dict[str, str]): the worker process environment.
        slots (BoundedSemaphore): the queue slots; this job's slot is released at the end.
        replay (Path | None): the replay fixture root, or None for inference.
        frontal_analysis_id (str | None): for a 3D photo set, the frontal photo's 2D analysis.

    Returns:
        None
    """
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
                image = {"width": width, "height": height, "gravity_available": photo_has_gravity(result)}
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
        response = {
            "scene": exported, "glb_url": glb_url, "image": image,
            "image_url": f"{PREFIX}/{job.name}/image.jpg" if mode == "2d" else None,
            "result_source": "replay" if replay is not None else "inference",
        }
        if frontal_analysis_id is not None:
            response["frontal_analysis_id"] = frontal_analysis_id
        (job / "response.json").write_text(json.dumps(response, allow_nan=False))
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
    for variable, option in (("DEMO_BOLT_SPACING_M", "--bolt-spacing-m"),
                             ("DEMO_DIAGONAL_BOLT_SPACING_M", "--diagonal-bolt-spacing-m")):
        if spacing := os.environ.get(variable):
            try:
                valid = math.isfinite(float(spacing)) and float(spacing) > 0
            except ValueError:
                valid = False
            if not valid:
                raise RuntimeError(f"{variable} must be a positive distance in metres")
            options += [option, spacing]

    return options, worker_env


def start_sam3_server(directory, worker_env):
    """
    Start the process that keeps SAM 3 loaded for every analysis.

    Analyses find it through HOLD_SAM3_SERVER, which worker_env carries. Until it has loaded,
    they wait for it; if it fails, each analysis loads SAM 3 itself.

    Args:
        directory (Path): the server's socket, key, state and log directory.
        worker_env (dict[str, str]): the environment of analysis workers, with the GPU selection.

    Returns:
        subprocess.Popen: the server process.
    """
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "hold_detection.perception.sam3_server", "--directory", str(directory),
               "--weights", str(Path(os.environ["DEMO_SAM_WEIGHTS"]).resolve()), "--device", "0"]
    with (directory / "server.log").open("a") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=worker_env)


def stop_sam3_server(process):
    """
    Stop the SAM 3 server process.

    Args:
        process (subprocess.Popen): the server process.

    Returns:
        None
    """
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def create_app():
    root = Path(os.environ.get("DEMO_API_ROOT", "runs/api")).resolve()
    token = os.environ.get("DEMO_API_TOKEN")
    if not token:
        raise RuntimeError("Set DEMO_API_TOKEN before starting the API")
    replay_path = os.environ.get("DEMO_API_REPLAY_ROOT")
    replay = Path(replay_path).resolve(strict=True) if replay_path else None
    replay_modes = set()
    sam3_directory = None
    if replay is None:
        options, worker_env = gpu_worker_config()
        if os.environ.get(SERVER_ENV):
            sam3_directory = Path(os.environ[SERVER_ENV]).resolve()
            worker_env[SERVER_ENV] = str(sam3_directory)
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
            sam3 = start_sam3_server(sam3_directory, worker_env) if sam3_directory else None
            try:
                with ThreadPoolExecutor(max_workers=1) as worker:
                    app.state.worker = worker
                    yield
            finally:
                if sam3 is not None:
                    stop_sam3_server(sam3)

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

    def job_status(job_id):
        """
        Read a job's folder and status record.

        Args:
            job_id (UUID | str): the analysis job ID.

        Returns:
            tuple[Path, dict]: the job folder and its status record.

        Raises:
            HTTPException: 404 for an unknown job.
        """
        job = root / str(job_id)
        path = job / "status.json"
        if not path.is_file():
            raise HTTPException(404, "Unknown analysis")
        return job, json.loads(path.read_text())

    def frontal_source(frontal_analysis_id):
        """
        Find the uploaded photo of a completed 2D analysis, to add it to a 3D photo set.

        Args:
            frontal_analysis_id (UUID): the 2D analysis of the frontal photo.

        Returns:
            Path: the photo as uploaded, with its gravity reading.

        Raises:
            HTTPException: 422 for an unknown or 3D analysis, 409 while it has not succeeded.
        """
        try:
            frontal_job, status = job_status(frontal_analysis_id)
        except HTTPException as error:
            raise HTTPException(422, "Unknown frontal analysis") from error
        if status["mode"] != "2d":
            raise HTTPException(422, "The frontal analysis must be a 2D analysis")
        if status["status"] != "succeeded":
            raise HTTPException(409, "The frontal analysis must complete first")
        photos = sorted(frontal_job.glob("input.*"))
        if len(photos) != 1:
            raise HTTPException(422, "The frontal photo is unavailable")
        return photos[0]

    @protected.post(
        PREFIX, status_code=202, response_model=AcceptedJob, tags=["Analysis"], operation_id="submitAnalysis",
        summary="Submit a wall capture",
        description=(
            "Send multipart form data. 2D: mode and one photo as file. 3D: mode and a video as file, or "
            "the close-up photos as repeated photos parts plus frontal_analysis_id, the completed 2D analysis "
            "of the frontal photo; the server adds that photo to the set. Poll the returned status_url."
        ),
        responses={**UPLOAD_ERRORS, 409: error_response("The frontal analysis has not completed yet.")},
    )
    def submit(
        mode: Annotated[Mode, Form(description="2d for a still photo; 3d for a video or a photo set.")],
        file: Annotated[UploadFile | None, File(
            description="2D: the photo. 3D: a video. Original filename with extension, such as wall.jpg or wall.mp4.",
        )] = None,
        photos: Annotated[list[UploadFile] | None, File(
            description="3D photo set: the close-ups, one part per photo, original filenames. At most 48 are used.",
        )] = None,
        frontal_analysis_id: Annotated[UUID | None, Form(
            description="3D photo set: the completed 2D analysis of the frontal photo, on which the route is picked.",
        )] = None,
    ):
        """
        Queue an analysis of a photo, a video, or a photo set with a frontal photo.

        Args:
            mode (str): "2d" or "3d".
            file (UploadFile | None): the photo (2D) or video (3D).
            photos (list[UploadFile] | None): the close-ups of a 3D photo set.
            frontal_analysis_id (UUID | None): the 2D analysis of a photo set's frontal photo.

        Returns:
            dict: the queued job's ID, mode, status and status URL.
        """
        if replay is not None and mode not in replay_modes:
            raise HTTPException(503, f"Replay has no saved {mode} result")
        photos = photos or []
        if (file is None) == (not photos):
            raise HTTPException(422, "Send one file, or a 3D photo set as photos parts")
        if photos and mode != "3d":
            raise HTTPException(422, "A photo set requires 3D mode")
        if frontal_analysis_id is not None and not photos:
            raise HTTPException(422, "A frontal photo belongs to a 3D photo set")
        uploads = [file] if file is not None else photos
        allowed = IMAGE_EXTENSIONS if mode == "2d" or photos else VIDEO_EXTENSIONS
        extensions = [Path(upload.filename or "").suffix.lower() for upload in uploads]
        if any(extension not in allowed for extension in extensions):
            raise HTTPException(415, "Upload a photo for 2D, and a video or photos for 3D")
        if not all(upload.size for upload in uploads):
            raise HTTPException(400, "The upload is empty")
        if sum(upload.size for upload in uploads) > max_upload:
            raise HTTPException(413, "Upload exceeds the configured limit")
        frontal = frontal_source(frontal_analysis_id) if frontal_analysis_id is not None else None
        if photos and len(photos) + (frontal is not None) < 3:
            raise HTTPException(422, "3D needs at least three overlapping photos")
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "The demo queue is full", headers={"Retry-After": "5"})

        job = root / str(uuid4())
        try:
            job.mkdir()
            job_options = list(options)
            if photos:
                media = job / "photos"
                media.mkdir()
                for index, (upload, extension) in enumerate(zip(photos, extensions)):
                    with (media / f"photo_{index:03d}{extension}").open("xb") as stream:
                        shutil.copyfileobj(upload.file, stream)
                if frontal is not None:
                    name = FRONTAL_NAME + frontal.suffix.lower()
                    shutil.copyfile(frontal, media / name)
                    job_options += ["--frontal-photo", name]
            else:
                media = job / f"input{extensions[0]}"
                with media.open("xb") as stream:
                    shutil.copyfileobj(file.file, stream)
            write_status(job, mode, "queued")
            app.state.worker.submit(run_analysis, job, media, mode, job_options, worker_env, slots, replay,
                                    str(frontal_analysis_id) if frontal_analysis_id is not None else None)
        except Exception:
            slots.release()
            if job.is_dir():
                shutil.rmtree(job)
            raise
        return {"id": job.name, "mode": mode, "status": "queued", "status_url": f"{PREFIX}/{job.name}"}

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

    @protected.post(
        f"{PREFIX}/{{job_id}}/frontal-planner-input", response_model=FrontalPlannerInput,
        response_model_exclude_unset=True, tags=["Planner"], operation_id="prepareFrontalPlannerInput",
        summary="Prepare planner input from holds picked on the frontal photo",
        description=(
            "For a 3D photo set submitted with frontal_analysis_id. Send the 2D hold IDs picked on the "
            "frontal photo; they are matched to 3D holds. Selected holds not found in 3D are left out and "
            "listed. The returned scene, in metres with Y up, is input to the external planner."
        ),
        responses={
            404: error_response("Unknown job ID."),
            409: error_response("The 3D analysis has not completed successfully."),
            422: {"model": ValidationErrorResponse, "description": (
                "Invalid selection; a start or finish hold not found in 3D; no frontal photo; or the 3D scale "
                "or up direction is unknown.")},
        },
    )
    def frontal_planner(job_id: UUID, selection: RouteSelection):
        """
        Build the route planner's input from 2D hold IDs picked on the frontal photo.

        Args:
            job_id (UUID): the 3D analysis job ID.
            selection (RouteSelection): 2D hold IDs, one or two 2D start IDs and the 2D finish ID.

        Returns:
            dict: the planner scene with 3D hold IDs, the 2D-to-3D hold links, the selected holds
                not found in 3D, the calibration sources and the result source.
        """
        job, status = job_status(job_id)
        if status["mode"] != "3d":
            raise HTTPException(422, "Frontal planner input requires a 3D analysis")
        if status["status"] != "succeeded":
            raise HTTPException(409, "The analysis must complete before preparing planner input")
        response = json.loads((job / "response.json").read_text())
        if not response.get("frontal_analysis_id"):
            raise HTTPException(422, "This 3D analysis was submitted without a frontal photo")
        frontal_job, _ = job_status(response["frontal_analysis_id"])
        frontal = json.loads((frontal_job / "response.json").read_text())
        try:
            result = frontal_planner_input(frontal["scene"], response["scene"], selection.hold_ids,
                                           selection.start_hold_ids, selection.top_hold_id)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        result.pop("matching")
        return {**result, "result_source": response.get("result_source", "inference")}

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
