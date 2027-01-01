import pytest

from app.analyzers.ball_speed_analyzer import BallSpeedAnalyzer
from app.analyzers.ball_trajectory_analyzer import BallTrajectoryAnalyzer
from app.analyzers.pitch_calibration_analyzer import PitchCalibrationAnalyzer
from app.schemas.ball import BallBounce, BallTrajectoryInput
from app.schemas.ball_speed import BallSpeedInput, BallSpeedOutput
from app.schemas.pitch_calibration import PitchCalibration, PitchCalibrationInput
from tests.unit.view_b_ball import BALL_RADIUS, RELEASE_FRAME, Delivery, make_ball_frames
from tests.unit.view_b_camera import HEIGHT, WIDTH, make_corners, project


def make_calibration() -> PitchCalibration:
    return PitchCalibrationAnalyzer().analyze(
        PitchCalibrationInput(corners=make_corners(), frame_width=WIDTH, frame_height=HEIGHT)
    )


def make_bounce(y: float, exact_frame: float) -> BallBounce:
    return BallBounce(
        frame_index=round(exact_frame),
        exact_frame=exact_frame,
        position=project(0, y, BALL_RADIUS),
    )


def measure(
    bounce: BallBounce | None,
    fps: float = 120,
    release: int | None = RELEASE_FRAME,
    release_position_meters: float = 0,
) -> BallSpeedOutput:
    data = BallSpeedInput(
        release_frame_index=release, bounce=bounce, calibration=make_calibration(), fps=fps
    )
    return BallSpeedAnalyzer(release_position_meters).analyze(data)


def test_analyze_when_bounce_is_known_computes_average_speed() -> None:
    result = measure(make_bounce(y=15, exact_frame=RELEASE_FRAME + 60))

    assert result.distance_meters == pytest.approx(15, abs=0.02)
    assert result.flight_seconds == pytest.approx(0.5)
    assert result.average_speed_kmh == pytest.approx(108, abs=0.2)
    assert result.is_plausible
    assert result.label == "average speed (release to bounce)"


@pytest.mark.parametrize("fps", [60, 120, 240])
@pytest.mark.parametrize("speed_kmh", [75, 110, 140])
def test_analyze_when_ball_was_tracked_measures_true_speed(fps: int, speed_kmh: float) -> None:
    frames = make_ball_frames(Delivery(speed_kmh=speed_kmh), fps, noise=0.5)
    trajectory = BallTrajectoryAnalyzer().analyze(
        BallTrajectoryInput(frames=frames, fps=fps, frame_height=HEIGHT)
    )

    assert measure(trajectory.bounce, fps).average_speed_kmh == pytest.approx(speed_kmh, rel=0.03)


def test_analyze_when_release_position_is_further_forward_uses_shorter_distance() -> None:
    result = measure(make_bounce(15, RELEASE_FRAME + 60), release_position_meters=1.5)

    assert result.distance_meters == pytest.approx(13.5, abs=0.02)


def test_analyze_when_capture_fps_is_wrong_marks_speed_as_implausible() -> None:
    result = measure(make_bounce(15, RELEASE_FRAME + 60), fps=30)

    assert result.average_speed_kmh == pytest.approx(27, abs=0.1)
    assert result.is_plausible is False


@pytest.mark.parametrize(
    ("bounce", "release"),
    [
        (None, RELEASE_FRAME),
        (make_bounce(15, 80), None),
        (make_bounce(15, RELEASE_FRAME), RELEASE_FRAME),
        (make_bounce(-1, 80), RELEASE_FRAME),
    ],
    ids=["no bounce", "no release", "bounce at release", "bounce behind release"],
)
def test_analyze_when_speed_cannot_be_measured_returns_nothing(
    bounce: BallBounce | None, release: int | None
) -> None:
    assert measure(bounce, release=release) == BallSpeedOutput()
