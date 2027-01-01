from app.analyzers.base_analyzer import BaseAnalyzer
from app.schemas.pitch_calibration import (
    BALL_RADIUS_METERS,
    HALF_STUMPS_WIDTH_METERS,
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
    PitchPoint,
)
from app.schemas.pitch_map import (
    LENGTH_STARTS,
    BallLength,
    BallLine,
    BatterHand,
    PitchMapInput,
    PitchMapOutput,
)

# A bounce further outside the pitch than this is a measuring error.
MAX_OUTSIDE_METERS = 1.0


class PitchMapAnalyzer(BaseAnalyzer[PitchMapInput, PitchMapOutput]):
    """Finds the line and length of the bounce point in view B."""

    def analyze(self, data: PitchMapInput) -> PitchMapOutput:
        nothing = PitchMapOutput(batter_hand=data.batter_hand)
        if data.bounce is None:
            return nothing
        ground = data.calibration.to_pitch_below(data.bounce.position, BALL_RADIUS_METERS)
        if ground is None or not self._is_near_pitch(ground):
            return nothing
        distance = PITCH_LENGTH_METERS - ground.y
        return PitchMapOutput(
            batter_hand=data.batter_hand,
            bounce=ground,
            meters_from_batter_stumps=distance,
            length=self._get_length(distance),
            line=self._get_line(ground.x, data.batter_hand),
        )

    @staticmethod
    def _is_near_pitch(ground: PitchPoint) -> bool:
        return (
            0 < ground.y < PITCH_LENGTH_METERS + MAX_OUTSIDE_METERS
            and abs(ground.x) < PITCH_WIDTH_METERS / 2 + MAX_OUTSIDE_METERS
        )

    @staticmethod
    def _get_length(distance: float) -> BallLength:
        return next(length for start, length in LENGTH_STARTS if distance >= start)

    @staticmethod
    def _get_line(x: float, batter_hand: BatterHand) -> BallLine:
        if abs(x) <= HALF_STUMPS_WIDTH_METERS + BALL_RADIUS_METERS:
            return BallLine.ON_THE_STUMPS
        # The bowler sees a right-hander's off side on the left.
        is_off_side = (x < 0) == (batter_hand is BatterHand.RIGHT)
        return BallLine.OUTSIDE_OFF if is_off_side else BallLine.OUTSIDE_LEG
