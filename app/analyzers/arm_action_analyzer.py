import math

from app.analyzers.base_analyzer import BaseAnalyzer
from app.schemas.arm_action import (
    ArmActionInput,
    ArmActionOutput,
    ElbowAngle,
)
from app.schemas.pose_frame import BowlingArm, Keypoint, PoseFrame


class ArmActionAnalyzer(BaseAnalyzer[ArmActionInput, ArmActionOutput]):
    """Measures the bowling elbow per frame.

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
        return ArmActionOutput(elbow_angles=elbow_angles)

    def _calculate_elbow_angle(self, pose: PoseFrame, arm: BowlingArm) -> float | None:
        shoulder = pose.get_confident(arm.shoulder, self._min_keypoint_confidence)
        elbow = pose.get_confident(arm.elbow, self._min_keypoint_confidence)
        wrist = pose.get_confident(arm.wrist, self._min_keypoint_confidence)
        if shoulder is None or elbow is None or wrist is None:
            return None
        return self._calculate_angle(shoulder, elbow, wrist)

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
