import math
from enum import StrEnum

from pydantic import BaseModel

from app.schemas.ball import BallBounce
from app.schemas.pitch_calibration import PitchCalibration, PitchPoint


class BatterHand(StrEnum):
    LEFT = "left"
    RIGHT = "right"


class BallLength(StrEnum):
    YORKER = "yorker"
    FULL = "full"
    GOOD = "good"
    BACK_OF_A_LENGTH = "back_of_a_length"
    SHORT = "short"


# Where each length starts, in meters from the batter's stumps, longest first.
LENGTH_STARTS = (
    (10.0, BallLength.SHORT),
    (8.0, BallLength.BACK_OF_A_LENGTH),
    (6.0, BallLength.GOOD),
    (2.0, BallLength.FULL),
    (-math.inf, BallLength.YORKER),
)


class BallLine(StrEnum):
    """Where the ball bounced compared with the stumps, for the given batter."""

    OUTSIDE_OFF = "outside_off"
    ON_THE_STUMPS = "on_the_stumps"
    OUTSIDE_LEG = "outside_leg"


class PitchMapInput(BaseModel):
    bounce: BallBounce | None
    calibration: PitchCalibration
    batter_hand: BatterHand


class PitchMapOutput(BaseModel):
    """Bounce point on the pitch. Values are None without a bounce on or near the pitch."""

    batter_hand: BatterHand
    bounce: PitchPoint | None = None
    meters_from_batter_stumps: float | None = None
    length: BallLength | None = None
    line: BallLine | None = None
