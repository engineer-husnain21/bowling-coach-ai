import numpy as np
import pytest

from app.analyzers.pitch_calibration_analyzer import PitchCalibrationAnalyzer
from app.core.exceptions import InvalidInputError
from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_calibration import (
    PitchCalibration,
    PitchCalibrationInput,
    PitchCorners,
    PitchPoint,
)
from tests.unit.view_b_camera import HEIGHT, WIDTH, make_corners, project

GROUND_POINTS = [(0.0, 0.0), (0.0, 20.12), (-0.4, 14.0), (1.2, 17.5), (0.3, 2.0)]


def calibrate(
    corners: PitchCorners, frame_width: int = WIDTH, frame_height: int = HEIGHT
) -> PitchCalibration:
    data = PitchCalibrationInput(
        corners=corners, frame_width=frame_width, frame_height=frame_height
    )
    return PitchCalibrationAnalyzer().analyze(data)


@pytest.mark.parametrize(("x", "y"), GROUND_POINTS)
def test_analyze_when_filmed_from_view_b_measures_ground_points(x: float, y: float) -> None:
    result = calibrate(make_corners()).to_pitch(project(x, y))

    assert result is not None
    assert (result.x, result.y) == pytest.approx((x, y), abs=0.01)


@pytest.mark.parametrize(("x", "y"), GROUND_POINTS)
def test_to_image_when_given_ground_point_returns_its_pixel(x: float, y: float) -> None:
    pixel = calibrate(make_corners()).to_image(PitchPoint(x=x, y=y))

    expected = project(x, y)
    assert pixel is not None
    assert (pixel.x, pixel.y) == pytest.approx((expected.x, expected.y), abs=0.1)


def test_analyze_when_frames_were_shrunk_scales_the_corners() -> None:
    calibration = calibrate(make_corners(), frame_width=1280, frame_height=720)
    pixel = project(-0.4, 14.0)

    result = calibration.to_pitch(ImagePoint(x=pixel.x * 1280 / WIDTH, y=pixel.y * 720 / HEIGHT))

    assert result is not None
    assert (result.x, result.y) == pytest.approx((-0.4, 14.0), abs=0.01)


def test_analyze_when_corners_are_marked_one_pixel_off_keeps_error_small() -> None:
    rng = np.random.default_rng(0)
    exact = make_corners()
    errors = []
    for _ in range(50):
        moved = {
            name: ImagePoint(
                x=getattr(exact, name).x + rng.uniform(-1, 1),
                y=getattr(exact, name).y + rng.uniform(-1, 1),
            )
            for name in ("bowler_left", "bowler_right", "batter_left", "batter_right")
        }
        result = calibrate(exact.model_copy(update=moved)).to_pitch(project(0, 14))
        assert result is not None
        errors.append(abs(result.y - 14))

    assert max(errors) < 0.3


def test_to_pitch_when_point_is_above_horizon_returns_none() -> None:
    assert calibrate(make_corners()).to_pitch(ImagePoint(x=WIDTH / 2, y=0)) is None


def test_to_image_when_point_is_behind_camera_returns_none() -> None:
    assert calibrate(make_corners()).to_image(PitchPoint(x=0, y=-20)) is None


def test_analyze_when_video_has_another_shape_raises_error() -> None:
    with pytest.raises(InvalidInputError, match="different shape"):
        calibrate(make_corners(), frame_width=720, frame_height=1280)


@pytest.mark.parametrize(
    ("swaps", "message"),
    [
        ({"bowler_left": "bowler_right", "bowler_right": "bowler_left"}, "left of the right"),
        ({"batter_left": "batter_right", "batter_right": "batter_left"}, "left of the right"),
        (
            {
                "bowler_left": "batter_left",
                "bowler_right": "batter_right",
                "batter_left": "bowler_left",
                "batter_right": "bowler_right",
            },
            "lower in the image",
        ),
    ],
)
def test_analyze_when_corners_are_in_wrong_order_raises_error(
    swaps: dict[str, str], message: str
) -> None:
    corners = make_corners()
    swapped = corners.model_copy(
        update={name: getattr(corners, other) for name, other in swaps.items()}
    )

    with pytest.raises(InvalidInputError, match=message):
        calibrate(swapped)


def test_analyze_when_far_end_looks_wider_raises_error() -> None:
    corners = make_corners().model_copy(
        update={"batter_left": ImagePoint(x=0, y=300), "batter_right": ImagePoint(x=1900, y=300)}
    )

    with pytest.raises(InvalidInputError, match="look wider"):
        calibrate(corners)


def test_calibration_when_saved_as_json_can_be_loaded_again() -> None:
    calibration = calibrate(make_corners())

    assert PitchCalibration.model_validate_json(calibration.model_dump_json()) == calibration
