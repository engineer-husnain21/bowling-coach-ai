import numpy as np
import pytest

from app.renderers import ball_trajectory_overlay_renderer
from app.renderers.ball_trajectory_overlay_renderer import (
    BOUNCE_COLOR,
    PATH_COLOR,
    BallTrajectoryOverlayRenderer,
)
from app.schemas.ball import BallBounce, BallPosition, BallTrajectoryOutput
from app.schemas.ball_speed import BallSpeedOutput
from app.schemas.marked_image import ImagePoint
from app.schemas.video import Image
from tests.unit.factories import make_video

TRAJECTORY = BallTrajectoryOutput(
    positions=[
        BallPosition(frame_index=index, x=100 + 50 * index, y=300, is_detected=True)
        for index in range(1, 7)
    ],
    bounce=BallBounce(frame_index=4, exact_frame=4.2, position=ImagePoint(x=310, y=300)),
)
SPEED = BallSpeedOutput(average_speed_kmh=112.4, is_plausible=True)


def render(
    trajectory: BallTrajectoryOutput = TRAJECTORY, speed: BallSpeedOutput = SPEED
) -> list[Image]:
    video = make_video(frame_count=8, width=900, height=720)
    result = BallTrajectoryOverlayRenderer().render(video, trajectory, speed, None)
    return [frame.image for frame in result.frames]


def has_color(image: Image, color: tuple[int, int, int]) -> bool:
    return bool((image == color).all(axis=2).any())


def test_render_when_ball_moves_grows_the_path() -> None:
    images = render()

    assert [has_color(image, PATH_COLOR) for image in images[:3]] == [False, False, True]
    widths = [np.ptp(np.flatnonzero((i == PATH_COLOR).all(axis=2).any(axis=0))) for i in images[2:]]
    assert widths[0] < widths[2] < widths[4] == widths[5]


def test_render_when_ball_has_bounced_marks_the_bounce() -> None:
    marked = [has_color(image, BOUNCE_COLOR) for image in render()]

    assert marked == [False] * 4 + [True] * 4


@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        (SPEED, {"112 km/h average speed (release to bounce)"}),
        (BallSpeedOutput(average_speed_kmh=450, is_plausible=False), set()),
        (BallSpeedOutput(), set()),
    ],
    ids=["plausible", "implausible", "unknown"],
)
def test_render_when_speed_is_shown_always_uses_full_label(
    speed: BallSpeedOutput, expected: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    texts: set[str] = set()
    monkeypatch.setattr(
        ball_trajectory_overlay_renderer,
        "draw_outlined_text",
        lambda _image, text, *_: texts.add(text),
    )

    render(speed=speed)

    assert texts == expected


def test_render_when_no_ball_was_found_returns_equal_frames() -> None:
    video = make_video(frame_count=2, width=900, height=720)

    result = BallTrajectoryOverlayRenderer().render(
        video, BallTrajectoryOutput(), BallSpeedOutput(), None
    )

    for before, after in zip(video.frames, result.frames, strict=True):
        assert np.array_equal(before.image, after.image)
        assert before.image is not after.image
