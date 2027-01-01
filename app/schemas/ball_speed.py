from pydantic import BaseModel, Field

from app.schemas.ball import BallBounce
from app.schemas.pitch_calibration import PitchCalibration

AVERAGE_SPEED_LABEL = "average speed (release to bounce)"


class BallSpeedInput(BaseModel):
    """Release and bounce from the same view B video."""

    release_frame_index: int | None
    bounce: BallBounce | None
    calibration: PitchCalibration
    fps: float = Field(gt=0)


class BallSpeedOutput(BaseModel):
    """Average speed (release to bounce). This is lower than the speed at release.

    Values are None when release or bounce was not found. `is_plausible` is False when no bowler
    could produce the speed, which usually means a wrong capture fps or a wrong ball track.
    """

    label: str = AVERAGE_SPEED_LABEL
    average_speed_kmh: float | None = None
    distance_meters: float | None = None
    flight_seconds: float | None = None
    is_plausible: bool | None = None
