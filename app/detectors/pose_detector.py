from collections.abc import Sequence
from typing import Protocol

from app.schemas.pose_frame import PoseFrame
from app.schemas.video import VideoFrame


class PoseDetector(Protocol):
    """Finds the bowler's body keypoints."""

    def detect(self, frames: Sequence[VideoFrame]) -> list[PoseFrame]:
        """Return one pose per frame, in order. A frame without a bowler has no keypoints."""
        ...
