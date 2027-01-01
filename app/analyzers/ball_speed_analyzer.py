from app.analyzers.base_analyzer import BaseAnalyzer
from app.schemas.ball_speed import BallSpeedInput, BallSpeedOutput
from app.schemas.pitch_calibration import BALL_RADIUS_METERS

KMH_PER_METER_PER_SECOND = 3.6

# Slower or faster than anyone bowls, as an average over the flight.
MIN_PLAUSIBLE_KMH = 40.0
MAX_PLAUSIBLE_KMH = 165.0


class BallSpeedAnalyzer(BaseAnalyzer[BallSpeedInput, BallSpeedOutput]):
    """Computes the average speed (release to bounce) in view B.

    The ball is in the air at release, where the calibration does not apply, so the release
    position is a fixed distance from the bowler's stumps. The bounce point is calibrated.
    """

    def __init__(self, release_position_meters: float) -> None:
        self._release_position_meters = release_position_meters

    def analyze(self, data: BallSpeedInput) -> BallSpeedOutput:
        if data.release_frame_index is None or data.bounce is None:
            return BallSpeedOutput()
        ground = data.calibration.to_pitch_below(data.bounce.position, BALL_RADIUS_METERS)
        seconds = (data.bounce.exact_frame - data.release_frame_index) / data.fps
        if ground is None or seconds <= 0 or ground.y <= self._release_position_meters:
            return BallSpeedOutput()
        distance = ground.y - self._release_position_meters
        speed = distance / seconds * KMH_PER_METER_PER_SECOND
        return BallSpeedOutput(
            average_speed_kmh=speed,
            distance_meters=distance,
            flight_seconds=seconds,
            is_plausible=MIN_PLAUSIBLE_KMH <= speed <= MAX_PLAUSIBLE_KMH,
        )
