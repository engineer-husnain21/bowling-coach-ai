import numpy as np
import pytest

from app.analyzers.arm_action_analyzer import ArmActionAnalyzer
from app.analyzers.keypoint_smoothing_analyzer import KeypointSmoothingAnalyzer
from app.analyzers.release_frame_analyzer import ReleaseFrameAnalyzer
from app.schemas.arm_action import ArmActionInput, ArmActionOutput
from app.schemas.keypoint_smoothing import KeypointSmoothingInput
from app.schemas.pose_frame import BowlingArm, Keypoint, KeypointName, PoseFrame
from app.schemas.release_frame import ReleaseFrameInput
from tests.unit.factories import make_arm_pose

ARM = BowlingArm.RIGHT
WRIST = KeypointName.RIGHT_WRIST
NOISE_PIXELS = 2.0


def smooth(poses: list[PoseFrame], fps: float = 60.0) -> list[PoseFrame]:
    analyzer = KeypointSmoothingAnalyzer(
        min_keypoint_confidence=0.5,
        max_gap_seconds=0.04,
        window_seconds=0.12,
        polynomial_order=2,
    )
    return analyzer.analyze(KeypointSmoothingInput(poses=poses, fps=fps)).poses


def add_noise(poses: list[PoseFrame], seed: int = 0) -> list[PoseFrame]:
    """Move every keypoint by random pixel errors, like a real pose model does."""
    rng = np.random.default_rng(seed)
    return [
        PoseFrame(
            frame_index=pose.frame_index,
            keypoints={
                name: Keypoint(
                    x=point.x + rng.normal(0, NOISE_PIXELS),
                    y=point.y + rng.normal(0, NOISE_PIXELS),
                    confidence=point.confidence,
                )
                for name, point in pose.keypoints.items()
            },
        )
        for pose in poses
    ]


def make_swing(fps: int, elbow_degrees: float = 165.0) -> list[PoseFrame]:
    """Swing the arm from hanging down, over the top at 0.4 s, and down again in 0.6 s."""
    times = np.arange(round(0.6 * fps)) / fps
    raises = np.interp(times, [0, 0.2, 0.4, 0.6], [-90, -60, 90, 250])
    return [make_arm_pose(index, degrees, elbow_degrees) for index, degrees in enumerate(raises)]


def make_wrist_track(
    points: list[tuple[float, float]], uncertain: set[int] | None = None
) -> list[PoseFrame]:
    """Return poses with only a wrist, with low confidence in the `uncertain` frames."""
    return [
        PoseFrame(
            frame_index=index,
            keypoints={
                WRIST: Keypoint(x=x, y=y, confidence=0.1 if index in (uncertain or set()) else 0.9)
            },
        )
        for index, (x, y) in enumerate(points)
    ]


def measure_arm(poses: list[PoseFrame], release: int | None = None) -> ArmActionOutput:
    data = ArmActionInput(poses=poses, arm=ARM, release_frame_index=release)
    return ArmActionAnalyzer(min_keypoint_confidence=0.5).analyze(data)


def measure_jitter(poses: list[PoseFrame], true_degrees: float) -> float:
    """Return the typical elbow angle error in degrees."""
    angles = [angle.angle_degrees for angle in measure_arm(poses).elbow_angles]
    assert None not in angles
    errors = np.array(angles, dtype=np.float64) - true_degrees
    return float(np.sqrt(np.mean(errors**2)))


@pytest.mark.parametrize("seed", range(5))
def test_analyze_when_still_arm_is_noisy_halves_angle_jitter(seed: int) -> None:
    noisy = add_noise([make_arm_pose(index, 20, 150) for index in range(60)], seed)

    assert measure_jitter(smooth(noisy), 150) < 0.5 * measure_jitter(noisy, 150)


@pytest.mark.parametrize(("fps", "max_ratio"), [(30, 0.9), (60, 0.7), (120, 0.55), (240, 0.45)])
def test_analyze_when_swinging_arm_is_noisy_reduces_angle_jitter(
    fps: int, max_ratio: float
) -> None:
    ratios = []
    for seed in range(10):
        noisy = add_noise(make_swing(fps), seed)
        ratios.append(measure_jitter(smooth(noisy, fps), 165) / measure_jitter(noisy, 165))

    assert np.mean(ratios) < max_ratio


def test_analyze_when_legal_action_is_noisy_reduces_false_extension() -> None:
    fps, release = 120, 48
    raw_extensions, smooth_extensions = [], []
    for seed in range(10):
        noisy = add_noise(make_swing(fps), seed)
        raw_check = measure_arm(noisy, release).extension_check
        smooth_check = measure_arm(smooth(noisy, fps), release).extension_check
        assert raw_check is not None
        assert smooth_check is not None
        raw_extensions.append(raw_check.extension_degrees)
        smooth_extensions.append(smooth_check.extension_degrees)

    # The elbow angle never changes here, so the true extension is 0.
    assert np.mean(smooth_extensions) < 0.5 * np.mean(raw_extensions)
    assert max(smooth_extensions) < 15


@pytest.mark.parametrize("fps", [30, 60, 120, 240])
def test_analyze_when_arm_swings_keeps_release_frame(fps: int) -> None:
    swing = make_swing(fps)
    analyzer = ReleaseFrameAnalyzer(min_keypoint_confidence=0.5)

    before = analyzer.analyze(ReleaseFrameInput(poses=swing, arm=ARM)).frame_index
    after = analyzer.analyze(ReleaseFrameInput(poses=smooth(swing, fps), arm=ARM)).frame_index

    assert before is not None
    assert after is not None
    assert abs(after - before) <= 1


def test_analyze_when_path_is_a_parabola_does_not_distort_it() -> None:
    points = [(3.0 * t, 0.5 * t**2) for t in range(20)]

    result = smooth(make_wrist_track(points))

    for (x, y), pose in zip(points, result, strict=True):
        assert (pose.keypoints[WRIST].x, pose.keypoints[WRIST].y) == pytest.approx((x, y))


def test_analyze_when_gap_is_short_fills_it_along_the_arc() -> None:
    points = [(3.0 * t, 0.5 * t**2) for t in range(12)]
    wrong = [(500.0, 500.0) if t in {5, 6} else point for t, point in enumerate(points)]

    result = smooth(make_wrist_track(wrong, uncertain={5, 6}))

    for frame in (5, 6):
        filled = result[frame].keypoints[WRIST]
        assert (filled.x, filled.y) == pytest.approx(points[frame])
        assert filled.confidence == 0.9


def test_analyze_when_gap_is_next_to_the_end_fills_it_with_a_line() -> None:
    points = [(10.0 * t, 5.0) for t in range(8)]

    result = smooth(make_wrist_track(points, uncertain={1}))

    assert result[1].keypoints[WRIST].x == pytest.approx(10)


def test_analyze_when_gap_is_long_leaves_it_empty() -> None:
    gap = {5, 6, 7}

    result = smooth(make_wrist_track([(10.0 * t, 5.0) for t in range(14)], uncertain=gap))

    assert {pose.frame_index for pose in result if not pose.keypoints} == gap


def test_analyze_when_track_starts_or_ends_uncertain_does_not_extend_it() -> None:
    result = smooth(make_wrist_track([(10.0 * t, 5.0) for t in range(8)], uncertain={0, 7}))

    assert [bool(pose.keypoints) for pose in result] == [False, *[True] * 6, False]


def test_analyze_when_position_jumps_after_long_gap_does_not_blend_both_sides() -> None:
    points = [(0.0, 0.0)] * 8 + [(300.0, 300.0)] * 8

    result = smooth(make_wrist_track(points, uncertain={6, 7, 8}))

    assert result[5].keypoints[WRIST].x == pytest.approx(0)
    assert result[9].keypoints[WRIST].x == pytest.approx(300)


@pytest.mark.parametrize("frame_count", [0, 1, 2, 4])
def test_analyze_when_clip_is_very_short_keeps_every_frame(frame_count: int) -> None:
    result = smooth(make_wrist_track([(float(t), 0.0) for t in range(frame_count)]))

    assert [pose.frame_index for pose in result] == list(range(frame_count))
    assert all(pose.keypoints for pose in result)


def test_analyze_when_called_does_not_change_input() -> None:
    poses = add_noise(make_swing(60))
    original = [pose.model_copy(deep=True) for pose in poses]

    smooth(poses)

    assert poses == original
