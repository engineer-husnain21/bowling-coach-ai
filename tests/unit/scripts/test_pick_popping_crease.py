from pathlib import Path

import cv2
import numpy as np
import pytest

from app.schemas.marked_image import ImagePoint
from app.schemas.no_ball import PoppingCrease
from scripts.pick_popping_crease import main
from scripts.point_picker import KEY_ENTER, KEY_ESCAPE
from tests.unit.scripts.conftest import Perform


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "view a.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30.0, (640, 480))
    writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()
    return path


def test_main_when_crease_is_confirmed_saves_it(video_path: Path, perform: Perform) -> None:
    perform([(300, 400), (340, 300), KEY_ENTER])

    assert main([str(video_path), "--output-dir", str(video_path.parent)]) == 0

    saved = video_path.parent / "view a_popping_crease.json"
    assert PoppingCrease.model_validate_json(saved.read_text(encoding="utf-8")) == PoppingCrease(
        first=ImagePoint(x=300, y=400),
        second=ImagePoint(x=340, y=300),
        image_width=640,
        image_height=480,
    )


def test_main_when_line_is_flat_does_not_save_it(video_path: Path, perform: Perform) -> None:
    perform([(100, 400), (500, 402), KEY_ENTER, KEY_ESCAPE])

    assert main([str(video_path), "--output-dir", str(video_path.parent)]) == 1
    assert not list(video_path.parent.glob("*.json"))
