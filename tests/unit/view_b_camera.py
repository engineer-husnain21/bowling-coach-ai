"""A simulated view B camera: behind the bowler's stumps, slightly raised."""

import math

from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_calibration import (
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
    PitchCorners,
)

WIDTH, HEIGHT = 1920, 1080
FOCAL_LENGTH = 1500.0
CAMERA_HEIGHT = 2.5
DISTANCE_BEHIND_STUMPS = 5.0
TILT = math.radians(10)


def project(x: float, y: float, height: float = 0.0, offset: float = 0.3) -> ImagePoint:
    """Return the pixel of a point given in pitch meters. `offset` is the camera's own x."""
    forward, up = y + DISTANCE_BEHIND_STUMPS, height - CAMERA_HEIGHT
    depth = forward * math.cos(TILT) - up * math.sin(TILT)
    down = -up * math.cos(TILT) - forward * math.sin(TILT)
    return ImagePoint(
        x=WIDTH / 2 + FOCAL_LENGTH * (x - offset) / depth,
        y=HEIGHT / 2 + FOCAL_LENGTH * down / depth,
    )


def make_corners() -> PitchCorners:
    half_width = PITCH_WIDTH_METERS / 2
    return PitchCorners(
        bowler_left=project(-half_width, 0),
        bowler_right=project(half_width, 0),
        batter_left=project(-half_width, PITCH_LENGTH_METERS),
        batter_right=project(half_width, PITCH_LENGTH_METERS),
        image_width=WIDTH,
        image_height=HEIGHT,
    )
