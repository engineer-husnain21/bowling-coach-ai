import asyncio
from pathlib import Path

import pytest

from app.repositories.video_repository import VideoRepository
from app.schemas.arm_action import ArmActionOutput
from app.schemas.bowling_analysis import (
    BowlingAnalysisInput,
    BowlingAnalysisOutput,
    BowlingAnalysisReport,
)
from app.schemas.pose_frame import BowlingArm
from app.schemas.release_frame import ReleaseFrameOutput
from scripts.run_phase1 import analyze_video, main, parse_args
from tests.unit.factories import make_video


class FakeOrchestrator:
    async def run(self, data: BowlingAnalysisInput) -> BowlingAnalysisOutput:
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
