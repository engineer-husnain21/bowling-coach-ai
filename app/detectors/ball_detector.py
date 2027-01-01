from collections.abc import Sequence
from typing import Protocol

from app.schemas.ball import BallFrame
from app.schemas.video import VideoFrame


class BallDetector(Protocol):
    """Finds everything that looks like a ball."""

    def detect(self, frames: Sequence[VideoFrame]) -> list[BallFrame]:
        """Return one result per frame, in order. False detections are expected."""
        ...
