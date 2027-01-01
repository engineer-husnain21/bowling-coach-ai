from pydantic import BaseModel, Field

from app.schemas.language import Language
from app.schemas.no_ball import NoBallVerdict
from app.schemas.pitch_map import BallLength, BallLine, BatterHand
from app.schemas.pose_frame import BowlingArm


class CoachMetrics(BaseModel):
    """The measurements the coach may talk about. None means not measured.

    The names are read by the language model, so each one says what it is and its unit.
    """

    bowling_arm: BowlingArm
    batter_hand: BatterHand | None = None
    elbow_extension_degrees: float | None = None
    elbow_extension_limit_degrees: float | None = None
    run_up_steps_per_second: float | None = None
    run_up_step_time_variation_percent: float | None = None
    front_foot_landing_seconds_before_release: float | None = None
    front_foot_check: NoBallVerdict | None = None
    ankle_past_popping_crease_cm: float | None = None
    average_speed_release_to_bounce_kmh: float | None = None
    ball_length: BallLength | None = None
    ball_line: BallLine | None = None
    bounce_meters_from_batter_stumps: float | None = None

    def has_measurement(self) -> bool:
        """Return whether anything was measured, apart from what the user entered."""
        entered = {"bowling_arm", "batter_hand"}
        return bool(self.model_dump(exclude=entered, exclude_none=True))


class CoachInput(BaseModel):
    metrics: CoachMetrics
    language: Language


class CoachImprovement(BaseModel):
    issue: str = Field(min_length=1)
    drill: str = Field(min_length=1)


class CoachOutput(BaseModel):
    """Feedback on one delivery. `spoken_feedback` is the text for the voice."""

    summary: str = Field(min_length=1)
    strengths: list[str]
    improvements: list[CoachImprovement] = Field(min_length=1)
    spoken_feedback: str = Field(min_length=1)
