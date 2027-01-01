import math

from app.analyzers.base_analyzer import BaseAnalyzer
from app.schemas.arm_action import (
    ArmActionInput,
    ArmActionOutput,
    ElbowAngle,
    ElbowExtensionCheck,
)
from app.schemas.pose_frame import BowlingArm, Keypoint, PoseFrame

ICC_EXTENSION_LIMIT_DEGREES = 15.0


class ArmActionAnalyzer(BaseAnalyzer[ArmActionInput, ArmActionOutput]):
    """Measures the bowling elbow per frame and how far it straightens before release.

    Angles come from a single 2D view, so they are approximations.
    """

    def __init__(self, min_keypoint_confidence: float) -> None:
        self._min_keypoint_confidence = min_keypoint_confidence

    def analyze(self, data: ArmActionInput) -> ArmActionOutput:
        elbow_angles = [
            ElbowAngle(
                frame_index=pose.frame_index,
                angle_degrees=self._calculate_elbow_angle(pose, data.arm),
            )
            for pose in data.poses
        ]
        return ArmActionOutput(
            elbow_angles=elbow_angles,
            extension_check=self._check_extension(data, elbow_angles),
        )

    def _calculate_elbow_angle(self, pose: PoseFrame, arm: BowlingArm) -> float | None:
        shoulder = pose.get_confident(arm.shoulder, self._min_keypoint_confidence)
        elbow = pose.get_confident(arm.elbow, self._min_keypoint_confidence)
        wrist = pose.get_confident(arm.wrist, self._min_keypoint_confidence)
        if shoulder is None or elbow is None or wrist is None:
            return None
        return self._calculate_angle(shoulder, elbow, wrist)

    def _check_extension(
        self, data: ArmActionInput, elbow_angles: list[ElbowAngle]
    ) -> ElbowExtensionCheck | None:
        """Compare straightening between arm-horizontal and release with the ICC limit.

        Returns None when either end of that window could not be measured, because a partial
        window could hide some of the straightening.
        """
        release_frame = data.release_frame_index
        if release_frame is None:
            return None
        horizontal_frame = self._find_horizontal_frame(data.poses, data.arm, release_frame)
        if horizontal_frame is None or horizontal_frame == release_frame:
            return None
        angles = {
            angle.frame_index: angle.angle_degrees
            for angle in elbow_angles
            if horizontal_frame <= angle.frame_index <= release_frame
            and angle.angle_degrees is not None
        }
        if horizontal_frame not in angles or release_frame not in angles:
            return None
        extension = self._calculate_largest_rise(list(angles.values()))
        return ElbowExtensionCheck(
            horizontal_frame_index=horizontal_frame,
            release_frame_index=release_frame,
            extension_degrees=extension,
            limit_degrees=ICC_EXTENSION_LIMIT_DEGREES,
            is_within_limit=extension <= ICC_EXTENSION_LIMIT_DEGREES,
        )

    def _find_horizontal_frame(
        self, poses: list[PoseFrame], arm: BowlingArm, release_frame: int
    ) -> int | None:
        """Return the first frame of the final upswing with the elbow at shoulder height or above.

        Returns None when the clip does not show the arm rising through horizontal.
        """
        horizontal_frame: int | None = None
        for pose in reversed(poses):
            if pose.frame_index > release_frame:
                continue
            shoulder = pose.get_confident(arm.shoulder, self._min_keypoint_confidence)
            elbow = pose.get_confident(arm.elbow, self._min_keypoint_confidence)
            if shoulder is None or elbow is None:
                continue
            if elbow.y > shoulder.y:
                return horizontal_frame
            horizontal_frame = pose.frame_index
        return None

    @staticmethod
    def _calculate_angle(start: Keypoint, vertex: Keypoint, end: Keypoint) -> float | None:
        """Return the angle at `vertex` in degrees, or None when two points coincide."""
        start_x, start_y = start.x - vertex.x, start.y - vertex.y
        end_x, end_y = end.x - vertex.x, end.y - vertex.y
        if (start_x == 0 and start_y == 0) or (end_x == 0 and end_y == 0):
            return None
        cross = start_x * end_y - start_y * end_x
        dot = start_x * end_x + start_y * end_y
        return math.degrees(math.atan2(abs(cross), dot))

    @staticmethod
    def _calculate_largest_rise(angles: list[float]) -> float:
        """Return the largest increase from any angle to a later one, or 0 if none increases."""
        lowest = angles[0]
        largest_rise = 0.0
        for angle in angles[1:]:
            largest_rise = max(largest_rise, angle - lowest)
            lowest = min(lowest, angle)
        return largest_rise
