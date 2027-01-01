import pytest

from app.analyzers.no_ball_analyzer import NoBallAnalyzer
from app.analyzers.run_up_analyzer import RunUpAnalyzer
from app.core.exceptions import InvalidInputError
from app.schemas.marked_image import ImagePoint
from app.schemas.no_ball import NoBallInput, NoBallOutput, NoBallVerdict, PoppingCrease
from app.schemas.pose_frame import BowlingArm, Keypoint, PoseFrame
from app.schemas.run_up import RunUpInput
from tests.unit.factories import add_noise
from tests.unit.view_a_bowler import GROUND_Y, make_run_up
from tests.unit.view_a_camera import HEIGHT, WIDTH, make_crease, make_landing_pose

ARM = BowlingArm.RIGHT


def analyze(
    poses: list[PoseFrame],
    landing: int | None = 0,
    crease: PoppingCrease | None = None,
    arm: BowlingArm = ARM,
    margin_cm: float = 10,
    bowler_height_cm: float = 180,
) -> NoBallOutput:
    data = NoBallInput(
        poses=poses,
        arm=arm,
        landing_frame_index=landing,
        crease=crease or make_crease(),
        frame_width=WIDTH,
        frame_height=HEIGHT,
        bowler_height_cm=bowler_height_cm,
    )
    return NoBallAnalyzer(min_keypoint_confidence=0.5, margin_cm=margin_cm).analyze(data)


@pytest.mark.parametrize(
    ("past_crease_cm", "verdict"),
    [
        (-40, NoBallVerdict.LEGAL),
        (-13, NoBallVerdict.LEGAL),
        (-7, NoBallVerdict.TOO_CLOSE_TO_CALL),
        (0, NoBallVerdict.TOO_CLOSE_TO_CALL),
        (7, NoBallVerdict.TOO_CLOSE_TO_CALL),
        (13, NoBallVerdict.NO_BALL),
        (40, NoBallVerdict.NO_BALL),
    ],
)
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("arm", list(BowlingArm))
def test_analyze_when_foot_lands_near_crease_returns_verdict(
    past_crease_cm: float, verdict: NoBallVerdict, direction: int, arm: BowlingArm
) -> None:
    pose = make_landing_pose(past_crease_cm, arm=arm, direction=direction)

    result = analyze([pose], crease=make_crease(direction), arm=arm)

    assert result.verdict is verdict
    assert result.ankle_past_crease_cm == pytest.approx(past_crease_cm, abs=1)


@pytest.mark.parametrize("nearer", [-1.0, -0.5, 0.5, 1.0])
def test_analyze_when_bowler_is_wide_on_the_crease_measures_same_distance(nearer: float) -> None:
    result = analyze([make_landing_pose(20, nearer=nearer)])

    assert result.ankle_past_crease_cm == pytest.approx(20, abs=1)


@pytest.mark.parametrize(
    ("margin_cm", "verdict"),
    [(5, NoBallVerdict.NO_BALL), (15, NoBallVerdict.TOO_CLOSE_TO_CALL)],
)
def test_analyze_when_margin_changes_changes_verdict(
    margin_cm: float, verdict: NoBallVerdict
) -> None:
    result = analyze([make_landing_pose(10)], margin_cm=margin_cm)

    assert result.verdict is verdict
    assert result.margin_cm == margin_cm


def test_analyze_when_height_setting_is_wrong_by_ten_cm_changes_distance_little() -> None:
    result = analyze([make_landing_pose(15)], bowler_height_cm=170)

    assert result.ankle_past_crease_cm == pytest.approx(15, abs=2)


@pytest.mark.parametrize("seed", range(10))
def test_analyze_when_keypoints_are_noisy_keeps_clear_verdicts(seed: int) -> None:
    for past_crease_cm, verdict in ((-20, NoBallVerdict.LEGAL), (20, NoBallVerdict.NO_BALL)):
        poses = add_noise([make_landing_pose(past_crease_cm)], seed, pixels=3)

        assert analyze(poses).verdict is verdict


def test_analyze_when_video_was_shrunk_scales_the_crease() -> None:
    pose = make_landing_pose(20)
    small = PoseFrame(
        frame_index=0,
        keypoints={
            name: Keypoint(x=point.x * 2 / 3, y=point.y * 2 / 3, confidence=1)
            for name, point in pose.keypoints.items()
        },
    )
    data = NoBallInput(
        poses=[small],
        arm=ARM,
        landing_frame_index=0,
        crease=make_crease(),
        frame_width=1280,
        frame_height=720,
        bowler_height_cm=180,
    )

    result = NoBallAnalyzer(min_keypoint_confidence=0.5, margin_cm=10).analyze(data)

    assert result.ankle_past_crease_cm == pytest.approx(20, abs=1)


@pytest.mark.parametrize(
    ("crease_shift", "verdict"),
    [
        (100, NoBallVerdict.LEGAL),
        (0, NoBallVerdict.TOO_CLOSE_TO_CALL),
        (-100, NoBallVerdict.NO_BALL),
    ],
)
def test_analyze_when_landing_comes_from_run_up_analyzer_judges_that_frame(
    crease_shift: float, verdict: NoBallVerdict
) -> None:
    poses = make_run_up(120)
    run_up = RunUpInput(poses=poses, arm=ARM, fps=120, release_frame_index=poses[-1].frame_index)
    landing = RunUpAnalyzer(min_keypoint_confidence=0.5).analyze(run_up).front_foot_landing
    assert landing is not None
    final_ankle_x = poses[-1].keypoints[ARM.front_ankle].x
    x = final_ankle_x + crease_shift
    crease = PoppingCrease(
        first=ImagePoint(x=x, y=GROUND_Y - 100),
        second=ImagePoint(x=x, y=GROUND_Y + 100),
        image_width=WIDTH,
        image_height=HEIGHT,
    )

    assert analyze(poses, landing.frame_index, crease).verdict is verdict


@pytest.mark.parametrize("landing", [None, 99])
def test_analyze_when_landing_is_unknown_returns_no_verdict(landing: int | None) -> None:
    result = analyze([make_landing_pose(20)], landing=landing)

    assert result.verdict is None
    assert result.ankle_past_crease_cm is None


@pytest.mark.parametrize("hidden", [ARM.front_ankle, ARM.back_ankle, ARM.front_knee, ARM.front_hip])
def test_analyze_when_leg_is_hidden_returns_no_verdict(hidden: str) -> None:
    pose = make_landing_pose(20)
    visible = {name: point for name, point in pose.keypoints.items() if name != hidden}

    assert analyze([PoseFrame(frame_index=0, keypoints=visible)]).verdict is None


@pytest.mark.parametrize(
    ("second", "message"),
    [((900, 810), "too flat"), ((510, 810), "further apart"), ((500, 800), "further apart")],
)
def test_analyze_when_crease_points_are_unusable_raises_error(
    second: tuple[float, float], message: str
) -> None:
    crease = PoppingCrease(
        first=ImagePoint(x=500, y=800),
        second=ImagePoint(x=second[0], y=second[1]),
        image_width=WIDTH,
        image_height=HEIGHT,
    )

    with pytest.raises(InvalidInputError, match=message):
        analyze([make_landing_pose(20)], crease=crease)
