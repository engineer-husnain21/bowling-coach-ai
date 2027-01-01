from pathlib import Path

from pydantic import BaseModel, Field

from app.schemas.arm_action import ArmActionOutput
from app.schemas.no_ball import NoBallOutput, PoppingCrease
from app.schemas.pose_frame import BowlingArm
from app.schemas.release_frame import ReleaseFrameOutput
from app.schemas.run_up import RunUpOutput
from app.schemas.video import Video, VideoMetadata

ACCURACY_NOTE = (
    "Elbow angles are approximations from a single 2D camera and are not an official ICC verdict. "
    "The release frame is estimated from body pose, not from the ball. "
    "The no-ball check uses the ankle, not the heel, and is not an umpiring decision."
)


class BowlingAnalysisInput(BaseModel):
    """A view A video. The no-ball check needs the marked popping crease."""

    video_path: Path
    arm: BowlingArm
    capture_fps: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    bowler_height_cm: float = Field(gt=0)
    popping_crease: PoppingCrease | None = None


class BowlingAnalysisReport(BaseModel):
    """Every view A metric for one delivery, without image data.

    `no_ball` is None when the popping crease was not marked.
    """

    metadata: VideoMetadata
    arm: BowlingArm
    release: ReleaseFrameOutput
    arm_action: ArmActionOutput
    run_up: RunUpOutput
    no_ball: NoBallOutput | None
    accuracy_note: str = ACCURACY_NOTE


class BowlingAnalysisOutput(BaseModel):
    report: BowlingAnalysisReport
    annotated_video: Video
