import asyncio
from pathlib import Path

import pytest

from app.core.config import Settings
from app.repositories.video_repository import VideoRepository
from app.schemas.arm_action import ArmActionOutput
from app.schemas.bowling_analysis import (
    BowlingAnalysisInput,
    BowlingAnalysisOutput,
    BowlingAnalysisReport,
)
from app.schemas.marked_image import ImagePoint
from app.schemas.no_ball import NoBallOutput, NoBallVerdict
from app.schemas.pose_frame import BowlingArm
from app.schemas.release_frame import ReleaseFrameOutput
from app.schemas.run_up import FrontFootLanding, RunUpOutput
from scripts.run_phase1 import log_summary, main, parse_args
from tests.unit.factories import make_video
from tests.unit.view_a_camera import make_crease


class FakeOrchestrator:
    def __init__(self) -> None:
        self.inputs: list[BowlingAnalysisInput] = []

    async def run(self, data: BowlingAnalysisInput) -> BowlingAnalysisOutput:
        self.inputs.append(data)
        video = make_video()
        report = BowlingAnalysisReport(
            metadata=video.metadata,
            arm=data.arm,
            release=ReleaseFrameOutput(frame_index=1),
            arm_action=ArmActionOutput(elbow_angles=[]),
            run_up=RunUpOutput(),
            no_ball=None,
        )
        return BowlingAnalysisOutput(report=report, annotated_video=video)


def test_parse_args_when_only_video_is_given_uses_right_arm() -> None:
    args = parse_args(["any folder/clip.mov"])

    assert args.video == Path("any folder/clip.mov")
    assert args.arm is BowlingArm.RIGHT


def test_parse_args_when_left_arm_is_given_uses_it() -> None:
    assert parse_args(["clip.mp4", "--arm", "left"]).arm is BowlingArm.LEFT


def test_main_when_crease_was_marked_uses_it_and_saves_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "my clip.mov"
    video.touch()
    outputs = tmp_path / "results"
    crease = make_crease()
    asyncio.run(VideoRepository(outputs).save_report(crease, "my clip_popping_crease"))
    orchestrator = FakeOrchestrator()
    monkeypatch.setattr("scripts.run_phase1.build_orchestrator", lambda _: orchestrator)

    assert main([str(video), "--output-dir", str(outputs), "--bowler-height", "182"]) == 0

    assert orchestrator.inputs[0].popping_crease == crease
    assert orchestrator.inputs[0].bowler_height_cm == 182
    saved = sorted(path.name for path in outputs.iterdir())
    assert saved == ["my clip_annotated.mp4", "my clip_popping_crease.json", "my clip_report.json"]


def test_main_when_video_is_missing_returns_error_code(tmp_path: Path) -> None:
    assert main([str(tmp_path / "missing.mp4")]) == 1


def test_main_when_arm_is_invalid_exits_with_usage_error() -> None:
    with pytest.raises(SystemExit):
        main(["clip.mp4", "--arm", "middle"])


@pytest.mark.parametrize("value", ["0", "-30", "fast", "nan", "inf"])
def test_parse_args_when_capture_fps_is_invalid_exits_with_usage_error(value: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(["clip.mp4", f"--capture-fps={value}"])


@pytest.mark.parametrize(
    ("flag", "setting", "expected"),
    [([], None, None), ([], 120.0, 120.0), (["--capture-fps", "240"], 120.0, 240.0)],
)
def test_main_when_flag_and_setting_are_given_prefers_the_flag(
    flag: list[str],
    setting: float | None,
    expected: float | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video = tmp_path / "clip.mp4"
    video.touch()
    orchestrator = FakeOrchestrator()
    settings = Settings(_env_file=None, capture_fps=setting, outputs_dir=tmp_path / "results")
    monkeypatch.setattr("scripts.run_phase1.get_settings", lambda: settings)
    monkeypatch.setattr("scripts.run_phase1.build_orchestrator", lambda _: orchestrator)

    assert main([str(video), *flag]) == 0
    assert orchestrator.inputs[0].capture_fps == expected


def test_log_summary_when_video_is_slow_motion_reports_real_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        "scripts.run_phase1.logger.info",
        lambda message, *args: messages.append(message % args if args else message),
    )
    report = BowlingAnalysisReport(
        metadata=make_video(fps=240).metadata,
        arm=BowlingArm.RIGHT,
        release=ReleaseFrameOutput(frame_index=120),
        arm_action=ArmActionOutput(elbow_angles=[]),
        run_up=RunUpOutput(
            steps_per_second=4,
            step_time_variation_percent=6,
            front_foot_landing=FrontFootLanding(
                frame_index=108, seconds_before_release=0.05, ankle=ImagePoint(x=0, y=0)
            ),
        ),
        no_ball=NoBallOutput(
            verdict=NoBallVerdict.TOO_CLOSE_TO_CALL, ankle_past_crease_cm=-4, margin_cm=10
        ),
    )

    log_summary(report)

    assert messages[0] == "Estimated release: frame 120 (0.50 s)"
    assert "Run-up: 4.0 steps per second, step time varies by 6%" in messages
    assert "Front foot landing: frame 108, 0.05 s before release" in messages
    assert (
        "Front foot check: too close to call "
        "(ankle 4 cm behind the popping crease, margin 10 cm)" in messages
    )
