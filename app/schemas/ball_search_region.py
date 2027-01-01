from pydantic import BaseModel, Field

from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_calibration import PitchCalibration


class BallSearchRegionInput(BaseModel):
    calibration: PitchCalibration
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)


class BallSearchRegion(BaseModel):
    """The part of a view B frame that the ball can fly through, in pixels.

    `outline` is a convex polygon. The sizes are the smallest and largest ball diameter that can
    appear inside it.
    """

    outline: list[ImagePoint] = Field(min_length=3)
    min_ball_size: float = Field(gt=0)
    max_ball_size: float = Field(gt=0)
