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
