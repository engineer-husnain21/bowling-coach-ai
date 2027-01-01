import pytest

from app.analyzers.keypoint_smoothing_analyzer import KeypointSmoothingAnalyzer
from app.analyzers.run_up_analyzer import RunUpAnalyzer
from app.schemas.keypoint_smoothing import KeypointSmoothingInput
from app.schemas.pose_frame import BowlingArm, PoseFrame
from app.schemas.run_up import RunUpInput, RunUpOutput
from tests.unit.factories import add_noise
from tests.unit.view_a_bowler import LANDING_TIME, RELEASE_TIME, STEP_TIMES, make_run_up


def analyze(poses: list[PoseFrame], fps: float, arm: BowlingArm = BowlingArm.RIGHT) -> RunUpOutput:
    data = RunUpInput(poses=poses, arm=arm, fps=fps, release_frame_index=poses[-1].frame_index)
    return RunUpAnalyzer(min_keypoint_confidence=0.5).analyze(data)


@pytest.mark.parametrize("fps", [30, 60, 120, 240])
def test_analyze_when_run_up_is_steady_measures_rhythm_without_delivery_stride(fps: int) -> None:
    result = analyze(make_run_up(fps), fps)

    times = [frame / fps for frame in result.step_frame_indices]
    assert times == pytest.approx(STEP_TIMES[:-2], abs=1.01 / fps)
    assert result.steps_per_second == pytest.approx(4, rel=0.03)
    assert result.step_time_variation_percent is not None
    assert result.step_time_variation_percent < 10


def test_analyze_when_steps_are_uneven_reports_more_variation() -> None:
    uneven = [0.25, 0.45, 0.8, 1.0, 1.35, 1.5, 1.85, 2.05]

    variation = analyze(make_run_up(120, uneven), 120).step_time_variation_percent

    assert variation is not None
    assert variation > 25


@pytest.mark.parametrize("fps", [30, 60, 120, 240])
def test_analyze_when_front_foot_lands_finds_the_frame(fps: int) -> None:
    poses = make_run_up(fps)

    landing = analyze(poses, fps).front_foot_landing

    tolerance = max(0.02, 1.01 / fps)
    assert landing is not None
    assert landing.frame_index / fps == pytest.approx(LANDING_TIME, abs=tolerance)
    assert landing.seconds_before_release == pytest.approx(
        RELEASE_TIME - LANDING_TIME, abs=tolerance
    )
    ankle = poses[landing.frame_index].keypoints[BowlingArm.RIGHT.front_ankle]
    assert (landing.ankle.x, landing.ankle.y) == (ankle.x, ankle.y)


@pytest.mark.parametrize("arm", list(BowlingArm))
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("camera_speed", [0.0, 900.0])
def test_analyze_when_arm_direction_or_camera_changes_gives_same_result(
    arm: BowlingArm, direction: int, camera_speed: float
) -> None:
    expected = analyze(make_run_up(120), 120)
    poses = make_run_up(120, arm=arm, direction=direction, camera_speed=camera_speed)

    result = analyze(poses, 120, arm)

    assert result.step_frame_indices == expected.step_frame_indices
    assert result.front_foot_landing is not None
    assert expected.front_foot_landing is not None
    assert result.front_foot_landing.frame_index == expected.front_foot_landing.frame_index


@pytest.mark.parametrize("seed", range(5))
def test_analyze_when_noisy_keypoints_are_smoothed_still_finds_steps_and_landing(
    seed: int,
) -> None:
    noisy = add_noise(make_run_up(120), seed, pixels=3)
    smoother = KeypointSmoothingAnalyzer(0.5, 0.04, 0.12, 2)
    poses = smoother.analyze(KeypointSmoothingInput(poses=noisy, fps=120)).poses

    result = analyze(poses, 120)

    assert len(result.step_frame_indices) == len(STEP_TIMES) - 2
    assert result.steps_per_second == pytest.approx(4, rel=0.05)
    assert result.front_foot_landing is not None
    assert result.front_foot_landing.frame_index / 120 == pytest.approx(LANDING_TIME, abs=0.04)


def test_analyze_when_tracking_was_lost_uses_only_steps_after_it() -> None:
    poses = make_run_up(60)
    for index in range(20, 40):
        poses[index] = PoseFrame(frame_index=index)

    result = analyze(poses, 60)

    assert all(frame >= 40 for frame in result.step_frame_indices)
    assert result.steps_per_second == pytest.approx(4, rel=0.05)


def test_analyze_when_clip_shows_only_delivery_stride_skips_rhythm() -> None:
    poses = [pose for pose in make_run_up(60) if pose.frame_index >= 1.6 * 60]

    result = analyze(poses, 60)

    assert result.step_frame_indices == []
    assert result.steps_per_second is None
    assert result.step_time_variation_percent is None
    assert result.front_foot_landing is not None


def test_analyze_when_front_foot_is_in_the_air_at_release_returns_no_landing() -> None:
    poses = [pose for pose in make_run_up(60) if pose.frame_index <= 1.92 * 60]

    assert analyze(poses, 60).front_foot_landing is None


def test_analyze_when_landing_was_before_the_clip_returns_no_landing() -> None:
    poses = [pose for pose in make_run_up(120) if pose.frame_index >= 2.08 * 120]

    assert analyze(poses, 120).front_foot_landing is None


def test_analyze_when_release_is_unknown_returns_nothing() -> None:
    data = RunUpInput(poses=make_run_up(30), arm=BowlingArm.RIGHT, fps=30, release_frame_index=None)

    assert RunUpAnalyzer(min_keypoint_confidence=0.5).analyze(data) == RunUpOutput()


def test_analyze_when_feet_are_never_visible_returns_nothing() -> None:
    poses = [PoseFrame(frame_index=index) for index in range(10)]

    assert analyze(poses, 30) == RunUpOutput()
