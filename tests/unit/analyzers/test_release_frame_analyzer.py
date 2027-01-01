import pytest

from app.analyzers.release_frame_analyzer import ReleaseFrameAnalyzer
from app.schemas.pose_frame import BowlingArm, PoseFrame
from app.schemas.release_frame import ReleaseFrameInput
from tests.unit.factories import make_arm_pose


def find_release(poses: list[PoseFrame], arm: BowlingArm = BowlingArm.RIGHT) -> int | None:
    data = ReleaseFrameInput(poses=poses, arm=arm)
    return ReleaseFrameAnalyzer(min_keypoint_confidence=0.5).analyze(data).frame_index


def make_swing(raises: list[float], arm: BowlingArm = BowlingArm.RIGHT) -> list[PoseFrame]:
    return [make_arm_pose(index, degrees, arm=arm) for index, degrees in enumerate(raises)]


@pytest.mark.parametrize("arm", list(BowlingArm))
def test_analyze_when_arm_swings_over_returns_highest_point(arm: BowlingArm) -> None:
    poses = make_swing([-90, -45, 0, 45, 88, 130, 175, 220], arm)

    assert find_release(poses, arm) == 4


def test_analyze_when_arm_is_raised_slowly_later_returns_the_fast_swing() -> None:
    delivery = [-90, -40, 10, 60, 85, 130, 180, 230]
    appeal = [-90, -60, -30, 0, 30, 60, 75, 90, 90, 90]

    assert find_release(make_swing([*delivery, *appeal])) == 4


def test_analyze_when_some_frames_are_missing_uses_visible_ones() -> None:
    poses = make_swing([-90, -45, 0, 45, 88, 130, 175, 220])
    poses[3] = PoseFrame(frame_index=3)

    assert find_release(poses) == 4


def test_analyze_when_arm_stays_low_returns_none() -> None:
    assert find_release(make_swing([-90, -60, -30, -60, -90])) is None


def test_analyze_when_no_pose_was_detected_returns_none() -> None:
    assert find_release([PoseFrame(frame_index=index) for index in range(3)]) is None
