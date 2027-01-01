import asyncio
from pathlib import Path

import pytest

from app.core.config import Settings
from app.detectors.ball_detector import BallDetector
from app.detectors.motion_ball_detector import MotionBallDetector
from app.detectors.yolo_ball_detector import YoloBallDetector
from app.repositories.video_repository import VideoRepository
from app.schemas.ball import BallBounce, BallPosition, BallTrajectoryOutput
from app.schemas.ball_analysis import BallAnalysisInput, BallAnalysisOutput, BallAnalysisReport
from app.schemas.ball_speed import BallSpeedOutput
from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_map import BallLength, BallLine, BatterHand, PitchMapOutput
from app.schemas.pose_frame import BowlingArm
from app.schemas.release_frame import ReleaseFrameOutput
from scripts.run_phase3 import build_ball_detector, log_summary, main
from tests.unit.factories import make_video
from tests.unit.view_b_camera import make_corners


def make_report(speed: BallSpeedOutput | None = None, has_ball: bool = True) -> BallAnalysisReport:
    trajectory = BallTrajectoryOutput(
        positions=[BallPosition(frame_index=20, x=0, y=0, is_detected=True)],
        bounce=BallBounce(frame_index=70, exact_frame=70.2, position=ImagePoint(x=0, y=0)),
    )
    return BallAnalysisReport(
        metadata=make_video(fps=120).metadata,
        arm=BowlingArm.RIGHT,
        release=ReleaseFrameOutput(frame_index=20),
        trajectory=trajectory if has_ball else BallTrajectoryOutput(),
        speed=speed or BallSpeedOutput(average_speed_kmh=112.3, is_plausible=True),
        pitch_map=PitchMapOutput(
            batter_hand=BatterHand.RIGHT,
            meters_from_batter_stumps=6.6,
            length=BallLength.GOOD,
            line=BallLine.OUTSIDE_OFF,
        ),
    )


class FakeOrchestrator:
    def __init__(self) -> None:
        self.inputs: list[BallAnalysisInput] = []

    async def run(self, data: BallAnalysisInput) -> BallAnalysisOutput:
        self.inputs.append(data)
        video = make_video()
        return BallAnalysisOutput(
            report=make_report(), annotated_video=video, pitch_map_image=video.frames[0].image
        )


@pytest.fixture
def orchestrator(monkeypatch: pytest.MonkeyPatch) -> FakeOrchestrator:
    fake = FakeOrchestrator()
    monkeypatch.setattr("scripts.run_phase3.build_orchestrator", lambda _: fake)
    return fake


@pytest.fixture
def messages(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    collected: list[str] = []

    def collect(message: str, *args: object) -> None:
        collected.append(message % args if args else message)

    monkeypatch.setattr("scripts.run_phase3.logger.info", collect)
    monkeypatch.setattr("scripts.run_phase3.logger.warning", collect)
    return collected


def test_main_when_corners_were_marked_saves_all_results(
    tmp_path: Path, orchestrator: FakeOrchestrator
) -> None:
    video = tmp_path / "view b.mp4"
    video.touch()
    outputs = tmp_path / "results"
    asyncio.run(VideoRepository(outputs).save_report(make_corners(), "view b_pitch_corners"))

    options = ["--output-dir", str(outputs), "--batter", "left", "--capture-fps", "240"]
    assert main([str(video), *options]) == 0

    assert orchestrator.inputs[0].corners == make_corners()
    assert orchestrator.inputs[0].batter_hand is BatterHand.LEFT
    assert orchestrator.inputs[0].capture_fps == 240
    assert sorted(path.name for path in outputs.iterdir()) == [
        "view b_ball.mp4",
        "view b_ball_report.json",
        "view b_pitch_corners.json",
        "view b_pitch_map.png",
    ]


def test_main_when_corners_are_missing_returns_error_code(
    tmp_path: Path, orchestrator: FakeOrchestrator
) -> None:
    video = tmp_path / "view b.mp4"
    video.touch()

    assert main([str(video), "--output-dir", str(tmp_path)]) == 1
    assert orchestrator.inputs == []


def test_log_summary_when_everything_was_measured_uses_full_speed_label(
    messages: list[str],
) -> None:
    log_summary(make_report())

    assert "Average speed (release to bounce): 112 km/h" in messages
    assert "Pitch map: Good, outside off, 6.6 m from the batter's stumps" in messages


def test_log_summary_when_speed_is_implausible_points_to_capture_fps(messages: list[str]) -> None:
    log_summary(make_report(BallSpeedOutput(average_speed_kmh=450, is_plausible=False)))

    assert any("450 km/h" in text and "--capture-fps" in text for text in messages)


def test_log_summary_when_ball_was_not_found_says_so(messages: list[str]) -> None:
    log_summary(make_report(has_ball=False))

    assert messages[-1].startswith("The ball was not found")


@pytest.mark.parametrize(
    ("name", "detector_type"), [("motion", MotionBallDetector), ("yolo", YoloBallDetector)]
)
def test_build_ball_detector_when_setting_changes_returns_that_detector(
    name: str, detector_type: type[BallDetector]
) -> None:
    settings = Settings(_env_file=None, ball_detector=name)

    assert type(build_ball_detector(settings)) is detector_type
