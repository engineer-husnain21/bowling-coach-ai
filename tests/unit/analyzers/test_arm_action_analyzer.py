import pytest

from app.analyzers.arm_action_analyzer import ArmActionAnalyzer
from app.schemas.arm_action import ArmActionInput, ArmActionOutput
from app.schemas.pose_frame import BowlingArm, PoseFrame
from tests.unit.factories import make_arm_pose

RAISES = [-60.0, -20.0, 10.0, 50.0, 90.0]


def analyze(
    poses: list[PoseFrame], release: int | None, arm: BowlingArm = BowlingArm.RIGHT
) -> ArmActionOutput:
    data = ArmActionInput(poses=poses, arm=arm, release_frame_index=release)
    return ArmActionAnalyzer(min_keypoint_confidence=0.5).analyze(data)


def make_delivery(elbow_angles: list[float]) -> list[PoseFrame]:
    """Swing the arm up through horizontal (frame 2) to release (frame 4)."""
    return [
        make_arm_pose(index, raise_degrees, elbow_degrees)
        for index, (raise_degrees, elbow_degrees) in enumerate(
            zip(RAISES, elbow_angles, strict=True)
        )
    ]


@pytest.mark.parametrize("elbow_degrees", [180.0, 150.0, 90.0, 30.0])
@pytest.mark.parametrize("arm", list(BowlingArm))
def test_analyze_when_arm_is_visible_measures_elbow_angle(
    elbow_degrees: float, arm: BowlingArm
) -> None:
    result = analyze([make_arm_pose(7, 40, elbow_degrees, arm=arm)], release=None, arm=arm)

    assert result.elbow_angles[0].frame_index == 7
    assert result.elbow_angles[0].angle_degrees == pytest.approx(elbow_degrees)


@pytest.mark.parametrize(
    "pose", [PoseFrame(frame_index=0), make_arm_pose(0, 40, 150, confidence=0.3)]
)
def test_analyze_when_arm_is_not_visible_returns_no_angle(pose: PoseFrame) -> None:
    assert analyze([pose], release=None).elbow_angles[0].angle_degrees is None


def test_analyze_when_elbow_straightens_beyond_limit_reports_it() -> None:
    check = analyze(make_delivery([100, 120, 150, 160, 172]), release=4).extension_check

    assert check is not None
    assert (check.horizontal_frame_index, check.release_frame_index) == (2, 4)
    assert check.extension_degrees == pytest.approx(22)
    assert not check.is_within_limit


def test_analyze_when_elbow_only_straightens_before_horizontal_is_within_limit() -> None:
    check = analyze(make_delivery([90, 120, 165, 168, 170]), release=4).extension_check

    assert check is not None
    assert check.extension_degrees == pytest.approx(5)
    assert check.is_within_limit


def test_analyze_when_elbow_bends_then_straightens_measures_from_the_bend() -> None:
    check = analyze(make_delivery([170, 170, 170, 150, 168]), release=4).extension_check

    assert check is not None
    assert check.extension_degrees == pytest.approx(18)


def test_analyze_when_elbow_only_bends_reports_zero_extension() -> None:
    check = analyze(make_delivery([180, 180, 175, 165, 160]), release=4).extension_check

    assert check is not None
    assert check.extension_degrees == 0


def test_analyze_when_release_is_unknown_skips_check() -> None:
    assert analyze(make_delivery([180] * 5), release=None).extension_check is None


def test_analyze_when_clip_starts_above_horizontal_skips_check() -> None:
    poses = make_delivery([180] * 5)[2:]

    assert analyze(poses, release=4).extension_check is None


def test_analyze_when_arm_is_hidden_at_release_skips_check() -> None:
    poses = [*make_delivery([180] * 5)[:4], PoseFrame(frame_index=4)]

    assert analyze(poses, release=4).extension_check is None
