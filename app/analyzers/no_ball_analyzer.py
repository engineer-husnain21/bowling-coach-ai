from app.analyzers.base_analyzer import BaseAnalyzer
from app.schemas.no_ball import NoBallInput, NoBallOutput, NoBallVerdict

# Typical body proportions, as fractions of standing height.
LEG_LENGTH_RATIO = 0.491
ANKLE_HEIGHT_RATIO = 0.039


class NoBallAnalyzer(BaseAnalyzer[NoBallInput, NoBallOutput]):
    """Compares the front ankle with the popping crease at landing, in view A.

    The ankle is not the heel, so a distance within the margin is too close to call. The bowler's
    height gives the scale, which is accurate enough for the short distances that matter here.
    """

    def __init__(self, min_keypoint_confidence: float, margin_cm: float) -> None:
        self._min_keypoint_confidence = min_keypoint_confidence
        self._margin_cm = margin_cm

    def analyze(self, data: NoBallInput) -> NoBallOutput:
        distance = self._measure_distance(data)
        return NoBallOutput(
            verdict=None if distance is None else self._judge(distance),
            ankle_past_crease_cm=distance,
            margin_cm=self._margin_cm,
        )

    def _measure_distance(self, data: NoBallInput) -> float | None:
        """Return how many cm the front ankle is past the crease, toward the batter."""
        crease = data.crease.resize(data.frame_width, data.frame_height)
        pose = next((p for p in data.poses if p.frame_index == data.landing_frame_index), None)
        if pose is None:
            return None
        front = pose.get_confident(data.arm.front_ankle, self._min_keypoint_confidence)
        back = pose.get_confident(data.arm.back_ankle, self._min_keypoint_confidence)
        leg_length = pose.measure_front_leg(data.arm, self._min_keypoint_confidence)
        if front is None or back is None or not leg_length or front.x == back.x:
            return None

        pixels_per_cm = leg_length / (LEG_LENGTH_RATIO * data.bowler_height_cm)
        # The crease is slanted in the image, so compare at the row where the foot meets the
        # ground, which is a little below the ankle.
        ground_y = front.y + ANKLE_HEIGHT_RATIO * data.bowler_height_cm * pixels_per_cm
        # In the delivery stride the front foot is always on the batter's side of the back foot.
        direction = 1 if front.x > back.x else -1
        return direction * (front.x - crease.get_x_at(ground_y)) / pixels_per_cm

    def _judge(self, distance_cm: float) -> NoBallVerdict:
        if abs(distance_cm) <= self._margin_cm:
            return NoBallVerdict.TOO_CLOSE_TO_CALL
        return NoBallVerdict.NO_BALL if distance_cm > 0 else NoBallVerdict.LEGAL
