import asyncio
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from app.analyzers.arm_action_analyzer import ArmActionAnalyzer
from app.analyzers.release_frame_analyzer import ReleaseFrameAnalyzer
from app.core.exceptions import AnalysisError
from app.orchestrators.bowling_analysis_orchestrator import BowlingAnalysisOrchestrator
from app.preprocessors.base_preprocessor import BasePreprocessor
from app.renderers.skeleton_overlay_renderer import SkeletonOverlayRenderer
from app.schemas.bowling_analysis import BowlingAnalysisInput, BowlingAnalysisOutput
from app.schemas.pose_frame import BowlingArm, PoseFrame
from app.schemas.video import Video, VideoFrame
from tests.unit.factories import make_arm_pose, make_video

VIDEO_PATH = Path("fake.mp4")


class FakeFrameExtractor(BasePreprocessor[Path]):
    def __init__(self, video: Video) -> None:
        self._video = video
        self.paths: list[Path] = []

    def process(self, source: Path) -> Video:
        self.paths.append(source)
        return self._video


class FakeStabilizer(BasePreprocessor[Video]):
    """Brightens every frame so tests can tell stabilized frames from raw ones."""

    def process(self, source: Video) -> Video:
        frames = [
            VideoFrame(index=frame.index, image=np.full_like(frame.image, 200))
            for frame in source.frames
        ]
        return Video(metadata=source.metadata, frames=frames)


class FakePoseDetector:
    def __init__(self, poses: list[PoseFrame]) -> None:
        self._poses = poses
        self.frames: Sequence[VideoFrame] = []

    def detect(self, frames: Sequence[VideoFrame]) -> list[PoseFrame]:
        self.frames = frames
        return self._poses


def run(
    poses: list[PoseFrame],
) -> tuple[BowlingAnalysisOutput, FakeFrameExtractor, FakePoseDetector]:
    extractor = FakeFrameExtractor(make_video(frame_count=len(poses), width=400, height=400))
    detector = FakePoseDetector(poses)
    orchestrator = BowlingAnalysisOrchestrator(
        frame_extractor=extractor,
        stabilizer=FakeStabilizer(),
        pose_detector=detector,
        release_frame_analyzer=ReleaseFrameAnalyzer(0.5),
        arm_action_analyzer=ArmActionAnalyzer(0.5),
        skeleton_renderer=SkeletonOverlayRenderer(0.5),
    )
    data = BowlingAnalysisInput(video_path=VIDEO_PATH, arm=BowlingArm.RIGHT)
    return asyncio.run(orchestrator.run(data)), extractor, detector


def test_run_when_delivery_is_visible_passes_data_through_every_step() -> None:
    swing = [(-60, 150), (-10, 150), (20, 150), (60, 160), (90, 170), (150, 170)]
    poses = [make_arm_pose(i, raised, elbow) for i, (raised, elbow) in enumerate(swing)]

    output, extractor, detector = run(poses)

    assert extractor.paths == [VIDEO_PATH]
    assert all((frame.image == 200).all() for frame in detector.frames)
    assert output.report.release.frame_index == 4
    check = output.report.arm_action.extension_check
    assert check is not None
    assert check.extension_degrees == pytest.approx(20)
    assert len(output.annotated_video.frames) == len(poses)
    assert not (output.annotated_video.frames[0].image == 200).all()


def test_run_when_arm_never_rises_returns_report_without_release() -> None:
    output, _, _ = run([make_arm_pose(index, -90) for index in range(3)])

    assert output.report.release.frame_index is None
    assert output.report.arm_action.extension_check is None


def test_run_when_nobody_is_found_raises_error() -> None:
    with pytest.raises(AnalysisError, match="No person"):
        run([PoseFrame(frame_index=0)])
