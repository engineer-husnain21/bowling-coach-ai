from pydantic import BaseModel, Field

from app.schemas.pose_frame import PoseFrame


class KeypointSmoothingInput(BaseModel):
    """Raw poses with one entry per frame, in order."""

    poses: list[PoseFrame]
    fps: float = Field(gt=0)


class KeypointSmoothingOutput(BaseModel):
    """Cleaned poses, one per input pose. Keypoints that could not be trusted are left out."""

    poses: list[PoseFrame]
