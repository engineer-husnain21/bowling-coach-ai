import pytest

from app.analyzers.pitch_calibration_analyzer import PitchCalibrationAnalyzer
from app.analyzers.pitch_map_analyzer import PitchMapAnalyzer
from app.schemas.ball import BallBounce
from app.schemas.pitch_calibration import PitchCalibrationInput
from app.schemas.pitch_map import (
    BallLength,
    BallLine,
    BatterHand,
    PitchMapInput,
    PitchMapOutput,
)
from tests.unit.view_b_ball import BALL_RADIUS
from tests.unit.view_b_camera import HEIGHT, WIDTH, make_corners, project

STUMPS_Y = 20.12


def analyze(
    x: float, y: float, batter_hand: BatterHand = BatterHand.RIGHT, height: float = BALL_RADIUS
) -> PitchMapOutput:
    calibration = PitchCalibrationAnalyzer().analyze(
        PitchCalibrationInput(corners=make_corners(), frame_width=WIDTH, frame_height=HEIGHT)
    )
    bounce = BallBounce(frame_index=50, exact_frame=50, position=project(x, y, height))
    data = PitchMapInput(bounce=bounce, calibration=calibration, batter_hand=batter_hand)
    return PitchMapAnalyzer().analyze(data)


@pytest.mark.parametrize(
    ("distance", "length"),
    [
        (0.5, BallLength.YORKER),
        (1.9, BallLength.YORKER),
        (2.1, BallLength.FULL),
        (5.9, BallLength.FULL),
        (6.1, BallLength.GOOD),
        (7.9, BallLength.GOOD),
        (8.1, BallLength.BACK_OF_A_LENGTH),
        (9.9, BallLength.BACK_OF_A_LENGTH),
        (10.1, BallLength.SHORT),
        (16.0, BallLength.SHORT),
    ],
)
def test_analyze_when_ball_bounces_returns_length(distance: float, length: BallLength) -> None:
    result = analyze(0, STUMPS_Y - distance)

    assert result.meters_from_batter_stumps == pytest.approx(distance, abs=0.05)
    assert result.length is length


@pytest.mark.parametrize(
    ("x", "batter_hand", "line"),
    [
        (-0.5, BatterHand.RIGHT, BallLine.OUTSIDE_OFF),
        (0.5, BatterHand.RIGHT, BallLine.OUTSIDE_LEG),
        (-0.5, BatterHand.LEFT, BallLine.OUTSIDE_LEG),
        (0.5, BatterHand.LEFT, BallLine.OUTSIDE_OFF),
        (0.0, BatterHand.RIGHT, BallLine.ON_THE_STUMPS),
        (-0.13, BatterHand.LEFT, BallLine.ON_THE_STUMPS),
        (-0.18, BatterHand.RIGHT, BallLine.OUTSIDE_OFF),
    ],
)
def test_analyze_when_batter_hand_changes_returns_line_for_that_batter(
    x: float, batter_hand: BatterHand, line: BallLine
) -> None:
    result = analyze(x, 14, batter_hand)

    assert result.bounce is not None
    assert result.bounce.x == pytest.approx(x, abs=0.01)
    assert result.line is line
    assert result.batter_hand is batter_hand


@pytest.mark.parametrize(("x", "y"), [(3.0, 14.0), (0.0, -1.0), (0.0, 25.0)])
def test_analyze_when_bounce_is_far_off_the_pitch_returns_nothing(x: float, y: float) -> None:
    assert analyze(x, y) == PitchMapOutput(batter_hand=BatterHand.RIGHT)


def test_analyze_when_there_is_no_bounce_returns_nothing() -> None:
    calibration = PitchCalibrationAnalyzer().analyze(
        PitchCalibrationInput(corners=make_corners(), frame_width=WIDTH, frame_height=HEIGHT)
    )
    data = PitchMapInput(bounce=None, calibration=calibration, batter_hand=BatterHand.LEFT)

    assert PitchMapAnalyzer().analyze(data) == PitchMapOutput(batter_hand=BatterHand.LEFT)
