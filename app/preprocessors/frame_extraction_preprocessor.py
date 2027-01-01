import math
from pathlib import Path

import cv2
import numpy as np

from app.core.exceptions import InvalidInputError, VideoProcessingError
from app.preprocessors.base_preprocessor import BasePreprocessor
from app.schemas.video import Image, Video, VideoFrame, VideoMetadata


class FrameExtractionPreprocessor(BasePreprocessor[Path]):
    """Decodes a video file into frames, shrinking large ones to limit memory use."""

    def __init__(self, max_frame_side: int, max_frame_count: int) -> None:
        self._max_frame_side = max_frame_side
        self._max_frame_count = max_frame_count

    def process(self, source: Path) -> Video:
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened():
                raise VideoProcessingError(f"Could not open video: {source}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise VideoProcessingError(f"Video has no valid frame rate: {source}")
            frames = self._read_frames(capture)
        finally:
            capture.release()

        if not frames:
            raise VideoProcessingError(f"Video has no readable frames: {source}")
        height, width = frames[0].image.shape[:2]
        metadata = VideoMetadata(fps=fps, width=width, height=height, frame_count=len(frames))
        return Video(metadata=metadata, frames=frames)

    def _read_frames(self, capture: cv2.VideoCapture) -> list[VideoFrame]:
        frames: list[VideoFrame] = []
        while True:
            is_read, image = capture.read()
            if not is_read:
                return frames
            if len(frames) == self._max_frame_count:
                raise InvalidInputError(
                    f"Video has more than {self._max_frame_count} frames. "
                    "Trim it to one delivery or raise MAX_FRAME_COUNT."
                )
            frames.append(VideoFrame(index=len(frames), image=self._shrink(np.asarray(image))))

    def _shrink(self, image: Image) -> Image:
        height, width = image.shape[:2]
        scale = self._max_frame_side / max(height, width)
        if scale >= 1:
            return image
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)
