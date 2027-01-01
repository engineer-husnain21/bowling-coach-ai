from pydantic import BaseModel

from app.schemas.pose_frame import BowlingArm, PoseFrame


class ReleaseFrameInput(BaseModel):
    poses: list[PoseFrame]
    arm: BowlingArm


class ReleaseFrameOutput(BaseModel):
    """Estimated release frame, or None when no delivery action was found."""

    frame_index: int | None
