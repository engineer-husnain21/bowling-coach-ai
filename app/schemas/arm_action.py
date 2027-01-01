from pydantic import BaseModel

from app.schemas.pose_frame import BowlingArm, PoseFrame


class ArmActionInput(BaseModel):
    poses: list[PoseFrame]
    arm: BowlingArm
    release_frame_index: int | None = None


class ElbowAngle(BaseModel):
    """Inner elbow angle: 180 is a straight arm. None when the arm was not clearly visible."""

    frame_index: int
    angle_degrees: float | None


class ElbowExtensionCheck(BaseModel):
    """2D estimate of elbow straightening. Not an official ICC verdict."""

    horizontal_frame_index: int
    release_frame_index: int
    extension_degrees: float
    limit_degrees: float
    is_within_limit: bool


class ArmActionOutput(BaseModel):
    elbow_angles: list[ElbowAngle]
    extension_check: ElbowExtensionCheck | None = None
