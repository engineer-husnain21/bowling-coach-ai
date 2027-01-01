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
from app.schemas.pose_frame import BowlingArm
from app.schemas.release_frame import ReleaseFrameOutput
from scripts.run_phase1 import analyze_video, log_summary, main, parse_args
from tests.unit.factories import make_video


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
        )
        return BowlingAnalysisOutput(report=report, annotated_video=video)


def test_parse_args_when_only_video_is_given_uses_right_arm() -> None:
    args = parse_args(["any folder/clip.mov"])

    assert args.video == Path("any folder/clip.mov")
    assert args.arm is BowlingArm.RIGHT


def test_parse_args_when_left_arm_is_given_uses_it() -> None:
    assert parse_args(["clip.mp4", "--arm", "left"]).arm is BowlingArm.LEFT


def test_analyze_video_when_video_exists_saves_results_named_after_it(tmp_path: Path) -> None:
    video = tmp_path / "my clip.mov"
    video.touch()
    outputs = tmp_path / "results"

    asyncio.run(analyze_video(video, BowlingArm.LEFT, FakeOrchestrator(), VideoRepository(outputs)))

    saved = sorted(path.name for path in outputs.iterdir())
    assert saved == ["my clip_annotated.mp4", "my clip_report.json"]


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
    )

    log_summary(report)

    assert messages[0] == "Estimated release: frame 120 (0.50 s)"
