from pydantic import BaseModel

from app.schemas.pose_frame import BowlingArm, PoseFrame


class ArmActionInput(BaseModel):
    poses: list[PoseFrame]
    arm: BowlingArm


class ElbowAngle(BaseModel):
    """Inner elbow angle: 180 is a straight arm. None when the arm was not clearly visible."""

    frame_index: int
    angle_degrees: float | None


class ArmActionOutput(BaseModel):
    elbow_angles: list[ElbowAngle]
