import numpy as np
import pytest

from app.analyzers.ball_search_region_analyzer import BallSearchRegionAnalyzer
from app.analyzers.ball_speed_analyzer import BallSpeedAnalyzer
from app.analyzers.ball_trajectory_analyzer import BallTrajectoryAnalyzer
from app.analyzers.pitch_calibration_analyzer import PitchCalibrationAnalyzer
from app.core.exceptions import DetectionError
from app.detectors.motion_ball_detector import MotionBallDetector
from app.detectors.white_filter import WhiteFilter
from app.schemas.ball import BallFrame, BallTrajectoryInput
from app.schemas.ball_search_region import BallSearchRegion, BallSearchRegionInput
from app.schemas.ball_speed import BallSpeedInput
from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_calibration import PitchCalibration, PitchCalibrationInput
from app.schemas.video import VideoFrame
from tests.unit.view_b_ball import RELEASE_FRAME, Delivery
from tests.unit.view_b_scene import (
    RED,
    SCENE_HEIGHT,
    SCENE_WIDTH,
    WHITE,
    locate_ball,
    make_scene,
    make_scene_corners,
)

FPS = 60
DELIVERY = Delivery(speed_kmh=100, bounce_x=-0.3, bounce_y=13.5, release_y=1.5)
WHITE_FILTER = WhiteFilter(max_saturation=80, min_brightness=150)

# A small plain image for tests of one blob at a time.
REGION = BallSearchRegion(
    outline=[
        ImagePoint(x=20, y=20),
        ImagePoint(x=180, y=20),
        ImagePoint(x=180, y=100),
        ImagePoint(x=20, y=100),
    ],
    min_ball_size=2,
    max_ball_size=12,
)


def make_frames(boxes: list[tuple[int, int, int, int]]) -> list[VideoFrame]:
    """Return green frames. Frame 5 has a white box at each x, y, width, height."""
    frames = [
        VideoFrame(index=index, image=np.full((120, 200, 3), (70, 120, 75), dtype=np.uint8))
        for index in range(12)
    ]
    for x, y, width, height in boxes:
        frames[5].image[y : y + height, x : x + width] = WHITE
    return frames


def detect(
    frames: list[VideoFrame],
    region: BallSearchRegion = REGION,
    white_filter: WhiteFilter | None = WHITE_FILTER,
) -> list[BallFrame]:
    return MotionBallDetector(min_difference=25, white_filter=white_filter).detect(frames, region)


def make_scene_calibration() -> PitchCalibration:
    return PitchCalibrationAnalyzer().analyze(
        PitchCalibrationInput(
            corners=make_scene_corners(), frame_width=SCENE_WIDTH, frame_height=SCENE_HEIGHT
        )
    )


def make_scene_region() -> BallSearchRegion:
    return BallSearchRegionAnalyzer(side_margin_meters=0.5, height_meters=3).analyze(
        BallSearchRegionInput(
            calibration=make_scene_calibration(),
            frame_width=SCENE_WIDTH,
            frame_height=SCENE_HEIGHT,
        )
    )


def count_found(results: list[BallFrame]) -> int:
    """Count the frames with a detection within 2 pixels of the true ball."""
    found = 0
    for result in results:
        x, y = locate_ball(DELIVERY, (result.frame_index - RELEASE_FRAME) / FPS)
        found += any(np.hypot(ball.x - x, ball.y - y) < 2 for ball in result.detections)
    return found


@pytest.fixture(scope="module")
def scene() -> list[VideoFrame]:
    return make_scene(DELIVERY, FPS)


@pytest.fixture(scope="module")
def white_balls(scene: list[VideoFrame]) -> list[BallFrame]:
    return detect(scene, make_scene_region())


def test_detect_when_small_blob_moves_returns_its_center_and_size() -> None:
    results = detect(make_frames([(60, 50, 5, 5)]))

    assert [len(result.detections) for result in results] == [0] * 5 + [1] + [0] * 6
    ball = results[5].detections[0]
    assert (ball.x, ball.y) == pytest.approx((62, 52))
    assert ball.size == pytest.approx(5.6, abs=0.1)


@pytest.mark.parametrize(
    "box",
    [(60, 50, 1, 1), (60, 50, 30, 30), (60, 50, 16, 3), (5, 5, 5, 5), (60, 110, 5, 5)],
    ids=["too small", "too large", "too long", "outside left", "outside below"],
)
def test_detect_when_blob_cannot_be_the_ball_ignores_it(box: tuple[int, int, int, int]) -> None:
    assert detect(make_frames([box]))[5].detections == []


def test_detect_when_blob_is_next_to_a_moving_person_ignores_it() -> None:
    alone = detect(make_frames([(150, 50, 5, 5), (60, 40, 30, 50)]))
    beside = detect(make_frames([(92, 50, 5, 5), (60, 40, 30, 50)]))

    assert len(alone[5].detections) == 1
    assert beside[5].detections == []


def test_detect_when_background_flickers_reports_no_movement() -> None:
    frames = make_frames([])
    for frame in frames:
        for x in range(30, 170, 10):
            if (frame.index + x // 10) % 3 == 0:
                frame.image[40:44, x : x + 4] = WHITE

    assert sum(len(result.detections) for result in detect(frames)) == 0


def test_detect_when_ball_is_filmed_finds_it_despite_trees_and_bowler(
    white_balls: list[BallFrame],
) -> None:
    frames_in_flight = round(18 / (100 / 3.6) * FPS)
    assert count_found(white_balls) >= 0.9 * frames_in_flight
    others = sum(len(result.detections) for result in white_balls) - count_found(white_balls)
    assert others < 2 * len(white_balls)


@pytest.mark.parametrize("has_white_filter", [True, False])
def test_detect_when_used_with_tracker_measures_average_speed(
    scene: list[VideoFrame], white_balls: list[BallFrame], has_white_filter: bool
) -> None:
    balls = white_balls if has_white_filter else detect(scene, make_scene_region(), None)

    trajectory = BallTrajectoryAnalyzer().analyze(
        BallTrajectoryInput(frames=balls, fps=FPS, frame_height=SCENE_HEIGHT)
    )
    speed = BallSpeedAnalyzer(release_position_meters=1.5).analyze(
        BallSpeedInput(
            release_frame_index=RELEASE_FRAME,
            bounce=trajectory.bounce,
            calibration=make_scene_calibration(),
            fps=FPS,
        )
    )

    assert speed.average_speed_kmh == pytest.approx(100, abs=3)


def test_detect_when_there_is_no_ball_leads_to_no_track() -> None:
    balls = detect(make_scene(None, FPS), make_scene_region())

    trajectory = BallTrajectoryAnalyzer().analyze(
        BallTrajectoryInput(frames=balls, fps=FPS, frame_height=SCENE_HEIGHT)
    )

    assert trajectory.positions == []


def test_detect_when_ball_is_red_needs_the_white_filter_off() -> None:
    frames = make_frames([])
    frames[5].image[50:55, 60:65] = RED

    assert detect(frames)[5].detections == []
    assert len(detect(frames, white_filter=None)[5].detections) == 1


def test_detect_when_there_are_too_few_frames_raises_error() -> None:
    assert detect([]) == []
    with pytest.raises(DetectionError, match="at least 5"):
        detect(make_frames([])[:3])
