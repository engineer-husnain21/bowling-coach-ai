from enum import StrEnum

from pydantic import BaseModel, Field

from app.core.exceptions import InvalidInputError
from app.schemas.marked_image import ImagePoint, MarkedImage
from app.schemas.pose_frame import BowlingArm, PoseFrame

# A line flatter than this, or a shorter one, does not show clearly where the crease is.
MIN_SLOPE = 0.2
MIN_LENGTH = 0.05


class PoppingCrease(MarkedImage):
    """Two points on the popping crease, marked in view A on the edge nearer the bowler's stumps."""

    first: ImagePoint
    second: ImagePoint

    def resize(self, frame_width: int, frame_height: int) -> "PoppingCrease":
        """Return the same crease on a resized copy of the video."""
        return PoppingCrease(
            first=self.to_frame(self.first, frame_width, frame_height),
            second=self.to_frame(self.second, frame_width, frame_height),
            image_width=frame_width,
            image_height=frame_height,
        )

    def get_x_at(self, y: float) -> float:
        """Return where the crease line crosses an image row."""
        run, rise = self.second.x - self.first.x, self.second.y - self.first.y
        if max(abs(run), abs(rise)) < MIN_LENGTH * self.image_height:
            raise InvalidInputError("Mark two crease points that are further apart")
        if abs(rise) < MIN_SLOPE * abs(run):
            raise InvalidInputError(
                "The popping crease looks too flat. Film side-on with the camera higher up."
            )
        return self.first.x + run * (y - self.first.y) / rise


class NoBallVerdict(StrEnum):
    LEGAL = "legal"
    NO_BALL = "no_ball"
    TOO_CLOSE_TO_CALL = "too_close_to_call"


class NoBallInput(BaseModel):
    """Smoothed view A poses, the landing frame from the run-up analyzer and the marked crease."""

    poses: list[PoseFrame]
    arm: BowlingArm
    landing_frame_index: int | None
    crease: PoppingCrease
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
    bowler_height_cm: float = Field(gt=0)


class NoBallOutput(BaseModel):
    """Front foot check. Not an official umpiring decision.

    `ankle_past_crease_cm` is positive when the ankle is on the batter's side of the crease. Both
    it and the verdict are None when the landing or the legs could not be seen.
    """

    verdict: NoBallVerdict | None = None
    ankle_past_crease_cm: float | None = None
    margin_cm: float
