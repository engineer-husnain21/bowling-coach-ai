import math
from enum import StrEnum

from pydantic import BaseModel, Field


class KeypointName(StrEnum):
    """The 17 COCO body keypoints, in model output order."""

    NOSE = "nose"
    LEFT_EYE = "left_eye"
    RIGHT_EYE = "right_eye"
    LEFT_EAR = "left_ear"
    RIGHT_EAR = "right_ear"
    LEFT_SHOULDER = "left_shoulder"
    RIGHT_SHOULDER = "right_shoulder"
    LEFT_ELBOW = "left_elbow"
    RIGHT_ELBOW = "right_elbow"
    LEFT_WRIST = "left_wrist"
    RIGHT_WRIST = "right_wrist"
    LEFT_HIP = "left_hip"
    RIGHT_HIP = "right_hip"
    LEFT_KNEE = "left_knee"
    RIGHT_KNEE = "right_knee"
    LEFT_ANKLE = "left_ankle"
    RIGHT_ANKLE = "right_ankle"


class BowlingArm(StrEnum):
    """The arm the bowler delivers the ball with."""

    LEFT = "left"
    RIGHT = "right"

    @property
    def shoulder(self) -> KeypointName:
        return KeypointName(f"{self.value}_shoulder")

    @property
    def elbow(self) -> KeypointName:
        return KeypointName(f"{self.value}_elbow")

    @property
    def wrist(self) -> KeypointName:
        return KeypointName(f"{self.value}_wrist")

    @property
    def front_hip(self) -> KeypointName:
        return KeypointName(f"{self._front_side}_hip")

    @property
    def front_knee(self) -> KeypointName:
        return KeypointName(f"{self._front_side}_knee")

    @property
    def front_ankle(self) -> KeypointName:
        return KeypointName(f"{self._front_side}_ankle")

    @property
    def back_ankle(self) -> KeypointName:
        return KeypointName(f"{self.value}_ankle")

    @property
    def _front_side(self) -> str:
        """The front foot in the delivery stride is opposite the bowling arm."""
        return "left" if self is BowlingArm.RIGHT else "right"


class Keypoint(BaseModel):
    """A body point in pixels. The y axis points down."""

    x: float
    y: float
    confidence: float = Field(ge=0, le=1)


class PoseFrame(BaseModel):
    """The bowler's pose in one frame. `keypoints` is empty when no bowler was found."""

    frame_index: int = Field(ge=0)
    keypoints: dict[KeypointName, Keypoint] = Field(default_factory=dict)

    def get_confident(self, name: KeypointName, min_confidence: float) -> Keypoint | None:
        """Return the keypoint, or None when it is missing or below `min_confidence`."""
        keypoint = self.keypoints.get(name)
        if keypoint is None or keypoint.confidence < min_confidence:
            return None
        return keypoint

    def measure_front_leg(self, arm: BowlingArm, min_confidence: float) -> float | None:
        """Return the hip-knee-ankle length in pixels, which does not change as the knee bends."""
        hip = self.get_confident(arm.front_hip, min_confidence)
        knee = self.get_confident(arm.front_knee, min_confidence)
        ankle = self.get_confident(arm.front_ankle, min_confidence)
        if hip is None or knee is None or ankle is None:
            return None
        return math.hypot(hip.x - knee.x, hip.y - knee.y) + math.hypot(
            knee.x - ankle.x, knee.y - ankle.y
        )
