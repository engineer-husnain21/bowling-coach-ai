import numpy as np

from app.renderers.pitch_map_renderer import BALL_COLOR, PitchMapRenderer
from app.schemas.pitch_calibration import PitchPoint
from app.schemas.pitch_map import BallLength, BallLine, BatterHand, PitchMapOutput
from app.schemas.video import Image


def render(x: float, y: float, hand: BatterHand = BatterHand.RIGHT) -> Image:
    return PitchMapRenderer().render(
        PitchMapOutput(
            batter_hand=hand,
            bounce=PitchPoint(x=x, y=y),
            meters_from_batter_stumps=20.12 - y,
            length=BallLength.GOOD,
            line=BallLine.OUTSIDE_OFF,
        )
    )


def find_ball(image: Image) -> tuple[float, float]:
    rows, columns = np.nonzero((image == BALL_COLOR).all(axis=2))
    return float(columns.mean()), float(rows.mean())


def test_render_when_bounce_moves_draws_ball_in_matching_place() -> None:
    near_left, far_right = find_ball(render(-0.5, 5)), find_ball(render(0.5, 15))

    assert far_right[0] - near_left[0] == 40
    assert near_left[1] - far_right[1] == 400


def test_render_when_there_is_no_bounce_draws_empty_pitch() -> None:
    image = PitchMapRenderer().render(PitchMapOutput(batter_hand=BatterHand.RIGHT))

    assert image.shape == render(0, 14).shape
    assert not (image == BALL_COLOR).all(axis=2).any()


def test_render_when_batter_is_left_handed_swaps_side_names() -> None:
    assert not np.array_equal(render(0, 14), render(0, 14, BatterHand.LEFT))
