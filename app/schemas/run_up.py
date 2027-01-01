from pydantic import BaseModel, Field

from app.schemas.marked_image import ImagePoint
from app.schemas.pose_frame import BowlingArm, PoseFrame


class RunUpInput(BaseModel):
    """Smoothed poses from view A: side-on, level with the bowling crease."""

    poses: list[PoseFrame]
    arm: BowlingArm
    fps: float = Field(gt=0)
    release_frame_index: int | None


class FrontFootLanding(BaseModel):
    """The moment the front foot is planted before release."""

    frame_index: int
    seconds_before_release: float
    ankle: ImagePoint


class RunUpOutput(BaseModel):
    """Run-up rhythm and front foot landing.

    `step_frame_indices` holds the run-up steps without the delivery stride, which is longer on
    purpose. Values that could not be measured are None.
    """

    step_frame_indices: list[int] = Field(default_factory=list)
    steps_per_second: float | None = None
    step_time_variation_percent: float | None = None
    front_foot_landing: FrontFootLanding | None = None
