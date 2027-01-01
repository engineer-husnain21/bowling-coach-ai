import cv2
import numpy as np
import pytest

from app.core.exceptions import InvalidInputError
from app.schemas.marked_image import ImagePoint
from scripts.point_picker import TEXT_BAND_HEIGHT, PointPicker


def reject_left_half(points: list[ImagePoint]) -> list[ImagePoint]:
    if any(point.x < 1000 for point in points):
        raise InvalidInputError("Too far left")
    return points


def make_picker(clicks: list[tuple[int, int]]) -> PointPicker:
    """Return a picker for two points on an image shown at half size."""
    image = np.zeros((1440, 2560, 3), dtype=np.uint8)
    picker = PointPicker(image, ("first", "second"), reject_left_half, "Good?")
    for x, y in clicks:
        picker.handle_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    return picker


def test_get_points_when_display_is_shrunk_returns_full_size_pixels() -> None:
    points = make_picker([(600, 100), (700, 200)]).get_points()

    assert points == [ImagePoint(x=1200, y=200), ImagePoint(x=1400, y=400)]


def test_get_points_when_a_point_is_undone_returns_none() -> None:
    picker = make_picker([(600, 100), (700, 200)])
    picker.undo()

    assert picker.get_points() is None


def test_get_points_when_check_fails_returns_none() -> None:
    assert make_picker([(600, 100), (10, 200)]).get_points() is None


def test_handle_mouse_when_click_is_extra_or_on_text_ignores_it() -> None:
    picker = make_picker([(600, 725), (600, 100), (700, 200), (800, 300)])

    assert picker.get_points() == [ImagePoint(x=1200, y=200), ImagePoint(x=1400, y=400)]


@pytest.mark.parametrize("cursor", [(0, 0), (1279, 719), (640, 360), (640, 779)])
@pytest.mark.parametrize("clicks", [[], [(600, 100), (700, 200)], [(600, 100), (10, 200)]])
def test_draw_when_cursor_is_anywhere_keeps_window_size(
    cursor: tuple[int, int], clicks: list[tuple[int, int]]
) -> None:
    picker = make_picker(clicks)
    picker.handle_mouse(cv2.EVENT_MOUSEMOVE, *cursor, 0, None)

    assert picker.draw().shape == (720 + TEXT_BAND_HEIGHT, 1280, 3)
