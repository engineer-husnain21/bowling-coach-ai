import numpy as np
import pytest

from app.analyzers.ball_trajectory_analyzer import BallTrajectoryAnalyzer
from app.schemas.ball import BallDetection, BallFrame, BallTrajectoryInput, BallTrajectoryOutput
from tests.unit.view_b_ball import RELEASE_FRAME, Delivery, make_ball_frames
from tests.unit.view_b_camera import HEIGHT, project

# A helmet and a mark on the ground: detected in every frame, with more confidence than the ball.
FALSE_POINTS = ((600.0, 300.0), (1000.0, 420.0))


def analyze(frames: list[BallFrame], fps: float = 120) -> BallTrajectoryOutput:
    data = BallTrajectoryInput(frames=frames, fps=fps, frame_height=HEIGHT)
    return BallTrajectoryAnalyzer().analyze(data)


def measure_path_errors(
    result: BallTrajectoryOutput, delivery: Delivery, fps: float = 120
) -> list[float]:
    errors = []
    for position in result.positions:
        true = project(*delivery.locate((position.frame_index - RELEASE_FRAME) / fps))
        errors.append(float(np.hypot(position.x - true.x, position.y - true.y)))
    return errors


@pytest.mark.parametrize("fps", [60, 120, 240])
def test_analyze_when_detections_are_clean_follows_whole_flight(fps: int) -> None:
    delivery = Delivery()
    frames = make_ball_frames(delivery, fps)

    result = analyze(frames, fps)

    assert [p.frame_index for p in result.positions] == [f.frame_index for f in frames]
    assert np.mean(measure_path_errors(result, delivery, fps)) < 1


@pytest.mark.parametrize("seed", range(5))
def test_analyze_when_false_balls_are_visible_follows_the_real_one(seed: int) -> None:
    delivery = Delivery()
    frames = make_ball_frames(
        delivery, 120, noise=1, miss_rate=0.2, false_points=FALSE_POINTS, seed=seed
    )

    result = analyze(frames)

    assert len(result.positions) > 0.9 * len(frames)
    assert np.mean(measure_path_errors(result, delivery)) < 2


def test_analyze_when_path_is_noisy_smooths_it() -> None:
    delivery = Delivery()
    frames = make_ball_frames(delivery, 240, noise=2)
    raw = [
        np.hypot(ball.x - true.x, ball.y - true.y)
        for frame in frames
        for ball in frame.detections
        for true in [project(*delivery.locate((frame.frame_index - RELEASE_FRAME) / 240))]
    ]

    assert np.mean(measure_path_errors(analyze(frames, 240), delivery, 240)) < 0.6 * np.mean(raw)


def test_analyze_when_frames_are_missed_fills_and_marks_them() -> None:
    delivery = Delivery()
    frames = make_ball_frames(delivery, 120)
    for missed in (10, 11, 12):
        frames[missed] = BallFrame(frame_index=frames[missed].frame_index)

    result = analyze(frames)

    filled = [p.frame_index - RELEASE_FRAME for p in result.positions if not p.is_detected]
    assert filled == [10, 11, 12]
    assert max(measure_path_errors(result, delivery)[10:13]) < 3


@pytest.mark.parametrize(
    "frames",
    [
        [],
        [BallFrame(frame_index=index) for index in range(30)],
        [
            BallFrame(
                frame_index=index,
                detections=[BallDetection(x=500, y=500, size=5, confidence=0.9)],
            )
            for index in range(30)
        ],
    ],
    ids=["no frames", "no detections", "only a still object"],
)
def test_analyze_when_no_ball_is_moving_returns_nothing(frames: list[BallFrame]) -> None:
    assert analyze(frames) == BallTrajectoryOutput()


@pytest.mark.parametrize("fps", [60, 120, 240])
@pytest.mark.parametrize(
    "delivery",
    [
        Delivery(speed_kmh=110, bounce_y=8),
        Delivery(speed_kmh=110, bounce_y=13.5),
        Delivery(speed_kmh=140, bounce_y=13.5),
        Delivery(speed_kmh=125, bounce_y=17.5),
        Delivery(speed_kmh=75, bounce_y=13.5),
    ],
    ids=["short", "good", "fast", "full", "spin"],
)
def test_analyze_when_ball_bounces_finds_the_moment_and_place(delivery: Delivery, fps: int) -> None:
    bounce = analyze(make_ball_frames(delivery, fps), fps).bounce

    assert bounce is not None
    assert (bounce.exact_frame - RELEASE_FRAME) / fps == pytest.approx(
        delivery.flight_seconds, abs=0.01
    )
    assert bounce.frame_index == round(bounce.exact_frame)
    true = project(*delivery.locate(delivery.flight_seconds))
    assert (bounce.position.x, bounce.position.y) == pytest.approx((true.x, true.y), abs=3)


def test_analyze_when_detections_are_noisy_rarely_misses_and_never_misplaces_bounce() -> None:
    delivery = Delivery()
    errors = []
    for seed in range(12):
        frames = make_ball_frames(
            delivery, 120, noise=1.5, miss_rate=0.2, false_points=FALSE_POINTS, seed=seed
        )
        bounce = analyze(frames).bounce
        if bounce is not None:
            errors.append(abs(bounce.exact_frame - RELEASE_FRAME - 120 * delivery.flight_seconds))

    assert len(errors) >= 10
    assert max(errors) < 3


def test_analyze_when_ball_is_a_full_toss_finds_no_bounce() -> None:
    result = analyze(make_ball_frames(Delivery(bounce_y=24), 120, noise=1))

    assert result.positions
    assert result.bounce is None
