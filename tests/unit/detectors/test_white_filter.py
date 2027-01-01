import numpy as np
import pytest

from app.detectors.white_filter import WhiteFilter


def accepts(*colors: tuple[int, int, int]) -> bool:
    return WhiteFilter(max_saturation=80, min_brightness=150).accepts(
        np.array(colors, dtype=np.uint8)
    )


@pytest.mark.parametrize("color", [(255, 255, 255), (235, 240, 240), (170, 165, 160)])
def test_accepts_when_object_is_white_returns_true(color: tuple[int, int, int]) -> None:
    assert accepts(color)


@pytest.mark.parametrize(
    "color",
    [(40, 40, 170), (70, 120, 75), (110, 150, 205), (90, 90, 90)],
    ids=["red ball", "grass", "skin", "shadow"],
)
def test_accepts_when_object_has_another_color_returns_false(color: tuple[int, int, int]) -> None:
    assert not accepts(color)


def test_accepts_when_edge_is_blurred_only_needs_a_white_core() -> None:
    white, mixed = (240, 240, 240), (70, 130, 75)

    assert accepts(white, mixed, mixed)
    assert not accepts(white, *[mixed] * 9)
