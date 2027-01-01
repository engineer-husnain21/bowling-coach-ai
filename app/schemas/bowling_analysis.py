from pathlib import Path

from pydantic import BaseModel, Field

from app.schemas.arm_action import ArmActionOutput
from app.schemas.pose_frame import BowlingArm
from app.schemas.release_frame import ReleaseFrameOutput
from app.schemas.video import Video, VideoMetadata

ACCURACY_NOTE = (
    "Elbow angles are approximations from a single 2D camera and are not an official ICC verdict. "
    "The release frame is estimated from body pose, not from the ball."
)


class BowlingAnalysisInput(BaseModel):
    video_path: Path
    arm: BowlingArm
    capture_fps: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class BowlingAnalysisReport(BaseModel):
    """Every metric for one delivery, without image data."""

    metadata: VideoMetadata
    arm: BowlingArm
    release: ReleaseFrameOutput
    arm_action: ArmActionOutput
    accuracy_note: str = ACCURACY_NOTE


class BowlingAnalysisOutput(BaseModel):
    report: BowlingAnalysisReport
    annotated_video: Video
