from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.core.exceptions import DetectionError
from app.core.logging import get_logger
from app.detectors.person_tracker import BowlerChoice, PersonTracker
from app.schemas.pose_frame import Keypoint, KeypointName, PoseFrame
from app.schemas.video import Image, VideoFrame

Array = NDArray[np.float64]

logger = get_logger(__name__)


def load_yolo_model(weights_path: Path) -> Any:  # noqa: ANN401
    """Load YOLO weights. Official weights are downloaded when the file is missing."""
    from ultralytics import YOLO  # Imported here because it is slow to load.

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights_path))


class YoloPoseDetector:
    """Pose detector that returns the bowler and leaves out everyone else."""

    def __init__(
        self,
        weights_path: Path,
        confidence_threshold: float,
        bowler_choice: BowlerChoice,
        model_loader: Callable[[Path], Any] = load_yolo_model,
    ) -> None:
        self._weights_path = weights_path
        self._confidence_threshold = confidence_threshold
        self._tracker = PersonTracker(bowler_choice)
        self._model_loader = model_loader
        self._model: Any = None

    def detect(self, frames: Sequence[VideoFrame]) -> list[PoseFrame]:
        detections = [self._predict(frame.image) for frame in frames]
        bowler = self._tracker.find_bowler([boxes for boxes, _ in detections])
        logger.info("Found the bowler in %d of %d frames", len(bowler), len(frames))
        return [
            PoseFrame(
                frame_index=frame.index,
                keypoints=self._to_keypoints(people[bowler[position]])
                if position in bowler
                else {},
            )
            for position, (frame, (_, people)) in enumerate(zip(frames, detections, strict=True))
        ]

    def _predict(self, image: Image) -> tuple[Array, Array]:
        """Return person boxes (n, 4) as x1, y1, x2, y2 and keypoints (n, 17, 3)."""
        try:
            if self._model is None:
                self._model = self._model_loader(self._weights_path)
            result = self._model.predict(image, conf=self._confidence_threshold, verbose=False)[0]
        except Exception as error:
            raise DetectionError(f"Pose model failed ({self._weights_path}): {error}") from error
        if result.boxes is None or result.keypoints is None or len(result.boxes.xyxy) == 0:
            return np.empty((0, 4)), np.empty((0, len(KeypointName), 3))
        return (
            np.asarray(result.boxes.xyxy.cpu(), dtype=np.float64),
            np.asarray(result.keypoints.data.cpu(), dtype=np.float64),
        )

    @staticmethod
    def _to_keypoints(person: Array) -> dict[KeypointName, Keypoint]:
        return {
            name: Keypoint(x=x, y=y, confidence=min(max(confidence, 0.0), 1.0))
            for name, (x, y, confidence) in zip(KeypointName, person.tolist(), strict=True)
        }
