import numpy as np
from pydantic import BaseModel, Field

PITCH_LENGTH_METERS = 20.12
PITCH_WIDTH_METERS = 3.05

Row = tuple[float, float, float]


class ImagePoint(BaseModel):
    """A position in an image, in pixels. The y axis points down."""

    x: float
    y: float


class PitchPoint(BaseModel):
    """A position on the ground, in meters, as seen by the bowler.

    The origin is the middle of the bowler's stumps. `y` grows toward the batter's stumps and
    `x` grows to the right.
    """

    x: float
    y: float


class PitchCorners(BaseModel):
    """The pitch corners in view B: filmed from behind the bowler's stumps, slightly raised.

    Each corner is where the edge of the pitch meets the line of the stumps at that end. Left and
    right are as seen in the image. The image size allows use on a resized copy of the video.
    """

    bowler_left: ImagePoint
    bowler_right: ImagePoint
    batter_left: ImagePoint
    batter_right: ImagePoint
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)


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

    def to_image(self, point: PitchPoint) -> ImagePoint | None:
        """Return the pixel of a ground position, or None when it is behind the camera."""
        x, y, scale = np.linalg.solve(np.array(self.image_to_pitch), (point.x, point.y, 1.0))
        if scale <= 0:
            return None
        return ImagePoint(x=float(x / scale), y=float(y / scale))
