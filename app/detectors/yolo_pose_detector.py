from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.core.exceptions import DetectionError
from app.core.logging import get_logger
from app.schemas.pose_frame import Keypoint, KeypointName, PoseFrame
from app.schemas.video import Image, VideoFrame

# Furthest the bowler may move between frames, as a fraction of their height in the image.
MAX_SHIFT_PER_FRAME = 0.25

Array = NDArray[np.float64]

logger = get_logger(__name__)


def load_yolo_model(weights_path: Path) -> Any:  # noqa: ANN401
    """Load YOLO weights. Official weights are downloaded when the file is missing."""
    from ultralytics import YOLO  # Imported here because it is slow to load.

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights_path))


class YoloPoseDetector:
    """Pose detector that follows one person: the largest when somebody is first seen."""

    def __init__(
        self,
        weights_path: Path,
        confidence_threshold: float,
        model_loader: Callable[[Path], Any] = load_yolo_model,
    ) -> None:
        self._weights_path = weights_path
        self._confidence_threshold = confidence_threshold
        self._model_loader = model_loader
        self._model: Any = None

    def detect(self, frames: Sequence[VideoFrame]) -> list[PoseFrame]:
        poses: list[PoseFrame] = []
        last_box: Array | None = None
        frames_since_seen = 1
        for frame in frames:
            boxes, people = self._predict(frame.image)
            person = self._select_person(boxes, last_box, frames_since_seen)
            if person is None:
                frames_since_seen += 1
                poses.append(PoseFrame(frame_index=frame.index))
                continue
            last_box = boxes[person]
            frames_since_seen = 1
            poses.append(
                PoseFrame(frame_index=frame.index, keypoints=self._to_keypoints(people[person]))
            )
        found = sum(1 for pose in poses if pose.keypoints)
        logger.info("Found a person in %d of %d frames", found, len(poses))
        return poses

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
    def _select_person(boxes: Array, last_box: Array | None, frames_since_seen: int) -> int | None:
        if len(boxes) == 0:
            return None
        if last_box is None:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            return int(np.argmax(areas))
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        last_center = (last_box[:2] + last_box[2:]) / 2
        distances = np.linalg.norm(centers - last_center, axis=1)
        nearest = int(np.argmin(distances))
        last_height = last_box[3] - last_box[1]
        if distances[nearest] > MAX_SHIFT_PER_FRAME * last_height * frames_since_seen:
            return None
        return nearest

    @staticmethod
    def _to_keypoints(person: Array) -> dict[KeypointName, Keypoint]:
        return {
            name: Keypoint(x=x, y=y, confidence=min(max(confidence, 0.0), 1.0))
            for name, (x, y, confidence) in zip(KeypointName, person.tolist(), strict=True)
        }
