from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.exceptions import DetectionError
from app.detectors.yolo_ball_detector import YoloBallDetector
from app.schemas.ball import BallDetection, BallFrame
from app.schemas.ball_search_region import BallSearchRegion
from app.schemas.marked_image import ImagePoint
from tests.unit.detectors.fake_tensor import FakeTensor
from tests.unit.factories import make_video

WEIGHTS = Path("fake.pt")
REGION = BallSearchRegion(
    outline=[
        ImagePoint(x=0, y=0),
        ImagePoint(x=200, y=0),
        ImagePoint(x=200, y=200),
        ImagePoint(x=0, y=200),
    ],
    min_ball_size=1,
    max_ball_size=20,
)


class FakeYoloModel:
    """Returns the given rows of x1, y1, x2, y2, confidence for each frame."""

    def __init__(self, rows_per_frame: list[list[tuple[float, ...]]]) -> None:
        self._rows = iter(rows_per_frame)
        self.options: list[dict[str, object]] = []

    def predict(self, image: object, **options: object) -> list[SimpleNamespace]:
        self.options.append(options)
        rows = np.array(next(self._rows), dtype=np.float32).reshape(-1, 5)
        boxes = SimpleNamespace(xyxy=FakeTensor(rows[:, :4]), conf=FakeTensor(rows[:, 4]))
        return [SimpleNamespace(boxes=boxes)]


def test_detect_when_balls_are_found_returns_those_inside_the_region() -> None:
    model = FakeYoloModel(
        [[(10, 20, 14, 26, 0.5), (100, 100, 110, 110, 0.25), (300, 90, 310, 100, 0.9)], []]
    )
    detector = YoloBallDetector(WEIGHTS, 0.1, 1280, 32, model_loader=lambda _: model)

    result = detector.detect(make_video(frame_count=2).frames, REGION)

    assert result == [
        BallFrame(
            frame_index=0,
            detections=[
                BallDetection(x=12, y=23, size=5, confidence=0.5),
                BallDetection(x=105, y=105, size=10, confidence=0.25),
            ],
        ),
        BallFrame(frame_index=1),
    ]


def test_detect_when_called_passes_settings_to_model() -> None:
    model = FakeYoloModel([[]])
    detector = YoloBallDetector(WEIGHTS, 0.1, 1280, 32, model_loader=lambda _: model)

    detector.detect(make_video(frame_count=1).frames, REGION)

    assert model.options == [{"conf": 0.1, "imgsz": 1280, "classes": [32], "verbose": False}]


def test_detect_when_model_cannot_load_raises_detection_error() -> None:
    def fail(path: Path) -> None:
        raise OSError("missing")

    detector = YoloBallDetector(WEIGHTS, 0.1, 1280, 32, model_loader=fail)

    with pytest.raises(DetectionError, match="missing"):
        detector.detect(make_video(frame_count=1).frames, REGION)
