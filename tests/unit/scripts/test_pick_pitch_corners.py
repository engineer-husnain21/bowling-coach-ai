from pathlib import Path

import cv2
import numpy as np
import pytest

from app.schemas.pitch_calibration import PitchCorners
from scripts.pick_pitch_corners import CORNER_ORDER, build_picker, main
from scripts.point_picker import KEY_ENTER, KEY_ESCAPE, KEY_UNDO
from tests.unit.scripts.conftest import Perform
from tests.unit.view_b_camera import HEIGHT, WIDTH, make_corners, project

DISPLAY_SCALE = 1280 / WIDTH


def get_clicks() -> list[tuple[int, int]]:
    """Return the correct clicks in display pixels."""
    points = [getattr(make_corners(), name) for name in CORNER_ORDER]
    return [(round(p.x * DISPLAY_SCALE), round(p.y * DISPLAY_SCALE)) for p in points]


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "view b.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30.0, (WIDTH, HEIGHT))
    writer.write(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
    writer.release()
    return path


def test_draw_when_corners_are_correct_marks_the_stumps() -> None:
    picker = build_picker(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
    for x, y in get_clicks():
        picker.handle_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)

    image = picker.draw()

    for stumps in (project(0, 0), project(0, 20.12)):
        x, y = round(stumps.x * DISPLAY_SCALE), round(stumps.y * DISPLAY_SCALE)
        nearby = image[y - 3 : y + 4, x - 3 : x + 4]
        assert (nearby == (255, 0, 255)).all(axis=2).any()


def test_main_when_corners_are_confirmed_saves_them(video_path: Path, perform: Perform) -> None:
    clicks = get_clicks()
    perform([clicks[0], (5, 5), KEY_UNDO, *clicks[1:3], KEY_ENTER, clicks[3], KEY_ENTER])

    assert main([str(video_path), "--output-dir", str(video_path.parent)]) == 0

    saved = video_path.parent / "view b_pitch_corners.json"
    corners = PitchCorners.model_validate_json(saved.read_text(encoding="utf-8"))
    assert (corners.image_width, corners.image_height) == (WIDTH, HEIGHT)
    for name in CORNER_ORDER:
        marked, expected = getattr(corners, name), getattr(make_corners(), name)
        assert (marked.x, marked.y) == pytest.approx((expected.x, expected.y), abs=1)


def test_main_when_corners_are_wrong_does_not_save_them(video_path: Path, perform: Perform) -> None:
    perform([*get_clicks()[::-1], KEY_ENTER, KEY_ESCAPE])

    assert main([str(video_path), "--output-dir", str(video_path.parent)]) == 1
    assert not list(video_path.parent.glob("*.json"))


def test_main_when_video_is_missing_returns_error_code(tmp_path: Path) -> None:
    assert main([str(tmp_path / "missing.mp4")]) == 1
