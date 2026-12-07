"""Public DeMoSearch HTTP types and OpenAPI documentation."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["2d", "3d"]
ResultSource = Literal["inference", "replay"]
Point2D = tuple[float, float]
Point3D = tuple[float, float, float]


class Health(BaseModel):
    status: Literal["ok"]
    result_source: ResultSource
    modes: list[Mode]


class Job(BaseModel):
    id: UUID
    mode: Mode


class AcceptedJob(Job):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "id": "d1875724-7548-4a24-814a-7a5e82f3def3",
        "mode": "3d",
        "status": "queued",
        "status_url": "/api/v1/analyses/d1875724-7548-4a24-814a-7a5e82f3def3",
    }]})

    status: Literal["queued"]
    status_url: str = Field(description="Relative URL to poll, using the same bearer token.")


class PendingJob(Job):
    status: Literal["queued", "running"]


class FailedJob(Job):
    status: Literal["failed"]
    error: str = Field(description="User-facing error. Include the job ID in support reports.")


class ImageSize(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    gravity_available: bool | None = Field(
        default=None, description="Whether the photo carries the phone's gravity reading. When false, a 3D "
        "analysis that includes this photo may need the up direction from the climber.",
    )


class Hold(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(description="Stable within this scene. Use it to link markers, route selections and planner output.")
    position: Point2D | Point3D | None = Field(
        default=None,
        description="Normalized XY in the prepared 2D image, or XYZ in the companion GLB. Null if unmapped.",
    )
    position_glb: Point3D | None = Field(default=None, description="Marker location in GLB coordinates.")
    hold_type: str | None = Field(default=None, description="Inferred grip type, or unknown when uncertain.")
    height_m: float | None = Field(default=None, description="Metric height from the bottom of the captured section.")
    hold_type_confidence: float | None = None
    height_from_wall_bottom: float | None = Field(
        default=None, description="Height relative to the captured section, in scene units.",
    )
    wall_angle_deg: float | None = None
    wall_normal: Point3D | None = None
    footprint_m: Point2D | None = None
    protrusion_m: float | None = None
    grip_area_m2: float | None = None
    slope_deg: float | None = None
    incut_angle_deg: float | None = None
    edge_depth_m: float | None = None
    n_faces: int | None = None
    surface_area_m2: float | None = None
    wall_like_area_frac: float | None = None
    plane_inliers: int | None = None
    height_3d: float | None = None
    aabb_volume_m3: float | None = None
    volume_m3: float | None = None
    geometry_status: Literal["multi_view", "single_view", "unmapped"] | None = None
    mean_color: tuple[int, int, int] | None = Field(default=None, description="Measured RGB, channels 0–255.")
    observation_ids: list[str] = Field(default_factory=list)
    is_start: bool = False
    is_top: bool = False
    is_finish: bool = False


class Observation(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    frame_id: str | None = None
    hold_type_confidence: float | None = None
    detection_confidence: float | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = Field(
        default=None, description="Left, top, right, bottom in source-frame pixels. In 2D, use the prepared JPEG.",
    )


class Wall(BaseModel):
    model_config = ConfigDict(extra="allow")

    glb_path: str | None = Field(default=None, description="Relative authenticated GLB URL for 3D.")
    glb_up_axis: Literal["y"] | None = Field(default=None, description="Null when upright orientation is unresolved.")
    scale_m_per_unit: float | None = None


class Scene(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: Literal["5.0"]
    analysis_mode: Mode
    units: Literal["normalized_image", "arbitrary", "meters"] | None = Field(
        default=None, description="Coordinate units. 2D uses positive Y down. Uncalibrated 3D uses arbitrary units.",
    )
    up_axis: Literal["y"] | None = Field(default=None, description="Y-up when 3D orientation was resolved.")
    wall_bottom_height: float | None = None
    wall_bottom_raw_min: float | None = None
    wall: Wall
    holds: list[Hold]
    observations: list[Observation] = Field(default_factory=list)
    start_hold_ids: list[str] = Field(default_factory=list)
    top_hold_id: str | None = None
    frontal_frame_id: str | None = Field(
        default=None, description="3D only: the frame of the frontal photo, or null without a registered one.",
    )


class CompletedJob(Job):
    status: Literal["succeeded"]
    scene: Scene
    image: ImageSize | None = Field(default=None, description="Dimensions of the prepared JPEG in 2D.")
    image_url: str | None = Field(default=None, description="Authenticated relative JPEG URL in 2D.")
    glb_url: str | None = Field(default=None, description="Authenticated relative GLB URL in 3D.")
    result_source: ResultSource = Field(default="inference", description="Replay returns saved data for integration tests.")
    frontal_analysis_id: UUID | None = Field(
        default=None, description="3D photo sets only: the 2D analysis of the frontal photo, included in the photo set.",
    )


JobStatus = Annotated[PendingJob | FailedJob | CompletedJob, Field(discriminator="status")]


class RouteSelection(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "hold_ids": ["hold_a", "hold_b", "hold_c"],
        "start_hold_ids": ["hold_a"],
        "top_hold_id": "hold_c",
    }]})

    hold_ids: list[str] = Field(min_length=2, description="Unique candidate holds from this analysis.")
    start_hold_ids: list[str] = Field(min_length=1, max_length=2, description="One or two start IDs from the selection.")
    top_hold_id: str = Field(min_length=1, description="Finish ID, included in the selection and distinct from any start.")


class PlannerInput(BaseModel):
    scene: Scene
    result_source: ResultSource


class HoldLink(BaseModel):
    frontal_hold_id: str = Field(description="The hold's ID in the frontal photo's 2D analysis.")
    hold_id: str = Field(description="The same hold's ID in the 3D analysis and the planner input.")
    method: Literal["box", "projection"] = Field(
        description="box: the hold boxes of both analyses overlap. projection: the 3D hold's centre "
        "projects into the 2D box, used when the 3D analysis found the hold in other photos only.",
    )
    iou: float | None = Field(default=None, description="The box overlap, for box matches.")


class Calibration(BaseModel):
    scale_source: Literal["bolt_grid", "known_length", "given"] = Field(description="Where the metric scale came from.")
    up_source: Literal["photo_gravity", "manual_reference", "camera_poses"] = Field(
        description="Where the up direction came from. camera_poses is an estimate, typically a few degrees off.",
    )


class FrontalPlannerInput(PlannerInput):
    hold_map: list[HoldLink] = Field(description="The selected 2D holds that were found in 3D. Use it to draw the plan.")
    unmatched_frontal_hold_ids: list[str] = Field(
        description="Selected 2D holds not found in 3D. They are left out of the planner input.",
    )
    calibration: Calibration


class APIError(BaseModel):
    detail: str


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="allow")

    loc: list[str | int]
    msg: str
    type: str


class ValidationErrorResponse(BaseModel):
    detail: str | list[ValidationIssue]


def error_response(description):
    return {"model": APIError, "description": description}


def artifact_response(media_type, description):
    return {
        200: {"description": description, "content": {
            media_type: {"schema": {"type": "string", "format": "binary"}},
        }},
        404: error_response("Unknown analysis or requested artifact unavailable."),
    }


UPLOAD_ERRORS = {
    400: error_response("Empty upload."),
    411: error_response("A multipart Content-Length header is required."),
    413: error_response("Upload exceeds the server limit, which defaults to 200 MiB."),
    415: error_response("The file extension is unsupported for this analysis mode."),
    429: {
        **error_response("The worker queue is full."),
        "headers": {"Retry-After": {"description": "Seconds before retrying.", "schema": {"type": "integer"}}},
    },
    503: error_response("This replay server has no saved result for the requested mode."),
}
