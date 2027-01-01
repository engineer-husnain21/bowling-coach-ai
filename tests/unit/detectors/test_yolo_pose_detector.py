from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray

from app.core.exceptions import DetectionError
from app.detectors.yolo_pose_detector import YoloPoseDetector
from app.schemas.pose_frame import KeypointName
from tests.unit.factories import make_video

WEIGHTS = Path("fake.pt")
Box = tuple[float, float, float, float]


class FakeTensor:
    def __init__(self, values: NDArray[np.float32]) -> None:
        self._values = values

    def __len__(self) -> int:
        return len(self._values)

    def cpu(self) -> NDArray[np.float32]:
        return self._values


class FakeYoloModel:
    """Returns the given person boxes per frame. Every keypoint sits on the box's left edge."""

    def __init__(self, boxes_per_frame: list[list[Box]]) -> None:
        self._results = iter(boxes_per_frame)
        self.confidences: list[float] = []

    def predict(self, image: object, conf: float, verbose: bool) -> list[SimpleNamespace]:
        self.confidences.append(conf)
        boxes = next(self._results)
        keypoints = np.zeros((len(boxes), len(KeypointName), 3), dtype=np.float32)
        for index, box in enumerate(boxes):
            keypoints[index] = (box[0], box[1], 0.9)
        box_array = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        return [
            SimpleNamespace(
                boxes=SimpleNamespace(xyxy=FakeTensor(box_array)),
                keypoints=SimpleNamespace(data=FakeTensor(keypoints)),
            )
        ]


def detect_left_edges(boxes_per_frame: list[list[Box]]) -> list[float | None]:
    """Return the left edge of the person followed in each frame."""
    model = FakeYoloModel(boxes_per_frame)
    detector = YoloPoseDetector(WEIGHTS, 0.4, model_loader=lambda _: model)
    poses = detector.detect(make_video(frame_count=len(boxes_per_frame)).frames)
    return [pose.keypoints[KeypointName.NOSE].x if pose.keypoints else None for pose in poses]


def test_detect_when_person_is_found_maps_all_keypoints() -> None:
    model = FakeYoloModel([[(10, 20, 50, 120)]])
    detector = YoloPoseDetector(WEIGHTS, 0.4, model_loader=lambda _: model)

    poses = detector.detect(make_video(frame_count=1).frames)

    assert set(poses[0].keypoints) == set(KeypointName)
    wrist = poses[0].keypoints[KeypointName.RIGHT_WRIST]
    assert (wrist.x, wrist.y) == (10, 20)
    assert wrist.confidence == pytest.approx(0.9)
    assert model.confidences == [0.4]


def test_detect_when_nobody_is_found_returns_empty_pose_per_frame() -> None:
    assert detect_left_edges([[], []]) == [None, None]


def test_detect_when_several_people_follows_the_largest_from_first_frame() -> None:
    bowler, umpire = (0, 0, 40, 100), (200, 0, 220, 50)
    moved_bowler, grown_umpire = (10, 0, 50, 100), (200, 0, 300, 300)

    assert detect_left_edges([[umpire, bowler], [grown_umpire, moved_bowler]]) == [0, 10]


def test_detect_when_bowler_disappears_does_not_jump_to_someone_else() -> None:
    bowler, umpire = (0, 0, 40, 100), (200, 0, 240, 100)

    assert detect_left_edges([[bowler], [umpire], [bowler, umpire]]) == [0, None, 0]


def test_detect_when_called_twice_loads_model_once() -> None:
    loads: list[Path] = []

    def load(path: Path) -> FakeYoloModel:
        loads.append(path)
        return FakeYoloModel([[], []])

    detector = YoloPoseDetector(WEIGHTS, 0.4, model_loader=load)
    frames = make_video(frame_count=1).frames
    detector.detect(frames)
    detector.detect(frames)

    assert loads == [WEIGHTS]


def test_detect_when_model_cannot_load_raises_detection_error() -> None:
    def fail(path: Path) -> None:
        raise OSError("missing")

    detector = YoloPoseDetector(WEIGHTS, 0.4, model_loader=fail)

    with pytest.raises(DetectionError, match="missing"):
        detector.detect(make_video(frame_count=1).frames)
