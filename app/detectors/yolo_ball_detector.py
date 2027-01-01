from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import DetectionError
from app.core.logging import get_logger
from app.detectors.yolo_model import load_yolo_model
from app.schemas.ball import BallDetection, BallFrame
from app.schemas.ball_search_region import BallSearchRegion
from app.schemas.video import Image, VideoFrame

logger = get_logger(__name__)


class YoloBallDetector:
    """Ball detector that uses one class of a YOLO model, such as the COCO "sports ball".

    A cricket ball is only a few pixels wide at the far end of the pitch, so `image_size` should
    be at least the width of the frames. YOLO shrinks them to its own default size otherwise.
    """

    def __init__(
        self,
        weights_path: Path,
        confidence_threshold: float,
        image_size: int,
        class_id: int,
        model_loader: Callable[[Path], Any] = load_yolo_model,
    ) -> None:
        self._weights_path = weights_path
        self._confidence_threshold = confidence_threshold
        self._image_size = image_size
        self._class_id = class_id
        self._model_loader = model_loader
        self._model: Any = None

    def detect(self, frames: Sequence[VideoFrame], region: BallSearchRegion) -> list[BallFrame]:
        results = [
            BallFrame(
                frame_index=frame.index,
                detections=[
                    ball for ball in self._predict(frame.image) if region.contains(ball.x, ball.y)
                ],
            )
            for frame in frames
        ]
        found = sum(1 for result in results if result.detections)
        logger.info("Found possible balls in %d of %d frames", found, len(results))
        return results

    def _predict(self, image: Image) -> list[BallDetection]:
        try:
            if self._model is None:
                self._model = self._model_loader(self._weights_path)
            boxes = self._model.predict(
                image,
                conf=self._confidence_threshold,
                imgsz=self._image_size,
                classes=[self._class_id],
                verbose=False,
            )[0].boxes
        except Exception as error:
            raise DetectionError(f"Ball model failed ({self._weights_path}): {error}") from error
        if boxes is None:
            return []
        corners = np.asarray(boxes.xyxy.cpu(), dtype=np.float64).tolist()
        confidences = np.asarray(boxes.conf.cpu(), dtype=np.float64).tolist()
        return [
            BallDetection(
                x=(left + right) / 2,
                y=(top + bottom) / 2,
                size=(right - left + bottom - top) / 2,
                confidence=min(max(confidence, 0.0), 1.0),
            )
            for (left, top, right, bottom), confidence in zip(corners, confidences, strict=True)
        ]
