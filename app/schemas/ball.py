from pydantic import BaseModel, Field

from app.schemas.marked_image import ImagePoint


class BallDetection(BaseModel):
    """One possible ball in a frame: its center and size in pixels."""

    x: float
    y: float
    size: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)


class BallFrame(BaseModel):
    """Everything in one frame that looks like a ball. Some or all may be false."""

    frame_index: int = Field(ge=0)
    detections: list[BallDetection] = Field(default_factory=list)


class BallTrajectoryInput(BaseModel):
    """Ball detections from view B, from release onward, in frame order."""

    frames: list[BallFrame]
    fps: float = Field(gt=0)
    frame_height: int = Field(gt=0)


class BallPosition(BaseModel):
    """Smoothed ball center in pixels. `is_detected` is False where a missed frame was filled."""

    frame_index: int
    x: float
    y: float
    is_detected: bool


class BallBounce(BaseModel):
    """The first bounce. `exact_frame` lies between frames because the ball rarely bounces on one.

    `position` is the ball center in pixels at that moment, not the point on the ground.
    """

    frame_index: int
    exact_frame: float
    position: ImagePoint


class BallTrajectoryOutput(BaseModel):
    """The ball path, empty when no ball was found. `bounce` is None for a full toss."""

    positions: list[BallPosition] = Field(default_factory=list)
    bounce: BallBounce | None = None
