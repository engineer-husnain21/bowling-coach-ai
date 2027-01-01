from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.ball import BallTrajectoryOutput
from app.schemas.ball_speed import AVERAGE_SPEED_LABEL, BallSpeedOutput
from app.schemas.pitch_calibration import PitchCorners
from app.schemas.pitch_map import BatterHand, PitchMapOutput
from app.schemas.pose_frame import BowlingArm
from app.schemas.release_frame import ReleaseFrameOutput
from app.schemas.video import Image, Video, VideoMetadata

ACCURACY_NOTE = (
    f"The speed is the {AVERAGE_SPEED_LABEL}, which is lower than the speed at release. It "
    "assumes a fixed release position, and the release frame is estimated from body pose."
)


class BallAnalysisInput(BaseModel):
    """A view B video with its marked pitch corners."""

    video_path: Path
    arm: BowlingArm
    batter_hand: BatterHand
    corners: PitchCorners
    capture_fps: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class BallAnalysisReport(BaseModel):
    """Every view B metric for one delivery, without image data."""

    metadata: VideoMetadata
    arm: BowlingArm
    release: ReleaseFrameOutput
    trajectory: BallTrajectoryOutput
    speed: BallSpeedOutput
    pitch_map: PitchMapOutput
    accuracy_note: str = ACCURACY_NOTE


class BallAnalysisOutput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    report: BallAnalysisReport
    annotated_video: Video
    pitch_map_image: Image
