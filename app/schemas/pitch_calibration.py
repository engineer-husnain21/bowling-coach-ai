import numpy as np
from pydantic import BaseModel, Field

from app.schemas.marked_image import ImagePoint, MarkedImage

PITCH_LENGTH_METERS = 20.12
PITCH_WIDTH_METERS = 3.05

HALF_STUMPS_WIDTH_METERS = 0.1143
BALL_RADIUS_METERS = 0.036

Row = tuple[float, float, float]


class PitchPoint(BaseModel):
    """A position on the ground, in meters, as seen by the bowler.

    The origin is the middle of the bowler's stumps. `y` grows toward the batter's stumps and
    `x` grows to the right.
    """

    x: float
    y: float


class PitchCorners(MarkedImage):
    """The pitch corners in view B: filmed from behind the bowler's stumps, slightly raised.

    Each corner is where the edge of the pitch meets the line of the stumps at that end. Left and
    right are as seen in the image.
    """

    bowler_left: ImagePoint
    bowler_right: ImagePoint
    batter_left: ImagePoint
    batter_right: ImagePoint


class PitchCalibrationInput(BaseModel):
    """Marked corners and the size of the frames that will be measured."""

    corners: PitchCorners
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)


class PitchCalibration(BaseModel):
    """Converts between frame pixels and meters on the pitch.

    Only points on the ground convert correctly. A ball in the air appears further away than it
    is. The camera must not move after the corners were marked.
    """

    image_to_pitch: tuple[Row, Row, Row]

    def to_pitch(self, point: ImagePoint) -> PitchPoint | None:
        """Return the ground position, or None for a point at or above the horizon."""
        x, y, scale = np.array(self.image_to_pitch) @ (point.x, point.y, 1.0)
        if scale <= 0:
            return None
        return PitchPoint(x=float(x / scale), y=float(y / scale))

    def to_pitch_below(self, point: ImagePoint, height_meters: float) -> PitchPoint | None:
        """Return the ground position directly below a point that is slightly above the ground."""
        ground = self.to_pitch(point)
        pixels_per_meter = None if ground is None else self.get_pixels_per_meter(ground)
        if pixels_per_meter is None:
            return None
        return self.to_pitch(ImagePoint(x=point.x, y=point.y + height_meters * pixels_per_meter))

    def get_pixels_per_meter(self, ground: PitchPoint) -> float | None:
        """Return the image scale at a ground position. It also holds for short heights above it."""
        left = self.to_image(PitchPoint(x=ground.x - 0.5, y=ground.y))
        right = self.to_image(PitchPoint(x=ground.x + 0.5, y=ground.y))
        if left is None or right is None:
            return None
        return right.x - left.x

    def to_image(self, point: PitchPoint) -> ImagePoint | None:
        """Return the pixel of a ground position, or None when it is behind the camera."""
        x, y, scale = np.linalg.solve(np.array(self.image_to_pitch), (point.x, point.y, 1.0))
        if scale <= 0:
            return None
        return ImagePoint(x=float(x / scale), y=float(y / scale))
