import asyncio
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from app.analyzers.arm_action_analyzer import ArmActionAnalyzer
from app.analyzers.base_analyzer import BaseAnalyzer
from app.analyzers.no_ball_analyzer import NoBallAnalyzer
from app.analyzers.release_frame_analyzer import ReleaseFrameAnalyzer
from app.analyzers.run_up_analyzer import RunUpAnalyzer
from app.core.exceptions import AnalysisError
from app.orchestrators.bowling_analysis_orchestrator import BowlingAnalysisOrchestrator
from app.preprocessors.base_preprocessor import BasePreprocessor
from app.renderers.skeleton_overlay_renderer import SkeletonOverlayRenderer
from app.schemas.bowling_analysis import BowlingAnalysisInput, BowlingAnalysisOutput
from app.schemas.frame_extraction import FrameExtractionInput
from app.schemas.keypoint_smoothing import KeypointSmoothingInput, KeypointSmoothingOutput
from app.schemas.marked_image import ImagePoint
from app.schemas.no_ball import NoBallVerdict, PoppingCrease
from app.schemas.pose_frame import BowlingArm, PoseFrame
from app.schemas.video import Video, VideoFrame
from tests.unit.factories import make_arm_pose, make_video
from tests.unit.view_a_bowler import GROUND_Y, make_run_up

VIDEO_PATH = Path("fake.mp4")


class FakeFrameExtractor(BasePreprocessor[FrameExtractionInput]):
    def __init__(self, video: Video) -> None:
        self._video = video
        self.sources: list[FrameExtractionInput] = []

    def process(self, source: FrameExtractionInput) -> Video:
        self.sources.append(source)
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


class FakeKeypointSmoother(BaseAnalyzer[KeypointSmoothingInput, KeypointSmoothingOutput]):
    """Returns the given poses, or the input poses when none are given."""

    def __init__(self, smoothed: list[PoseFrame] | None) -> None:
        self._smoothed = smoothed

    def analyze(self, data: KeypointSmoothingInput) -> KeypointSmoothingOutput:
        return KeypointSmoothingOutput(poses=self._smoothed or data.poses)


def run(
    poses: list[PoseFrame],
    smoothed: list[PoseFrame] | None = None,
    crease: PoppingCrease | None = None,
) -> tuple[BowlingAnalysisOutput, FakeFrameExtractor, FakePoseDetector]:
    extractor = FakeFrameExtractor(
        make_video(frame_count=len(poses), width=400, height=400, fps=240)
    )
    detector = FakePoseDetector(poses)
    orchestrator = BowlingAnalysisOrchestrator(
        frame_extractor=extractor,
        stabilizer=FakeStabilizer(),
        pose_detector=detector,
        keypoint_smoothing_analyzer=FakeKeypointSmoother(smoothed),
        release_frame_analyzer=ReleaseFrameAnalyzer(0.5),
        arm_action_analyzer=ArmActionAnalyzer(0.5),
        run_up_analyzer=RunUpAnalyzer(0.5),
        no_ball_analyzer=NoBallAnalyzer(0.5, margin_cm=10),
        skeleton_renderer=SkeletonOverlayRenderer(0.5),
    )
    data = BowlingAnalysisInput(
        video_path=VIDEO_PATH,
        arm=BowlingArm.RIGHT,
        capture_fps=240,
        bowler_height_cm=180,
        popping_crease=crease,
    )
    return asyncio.run(orchestrator.run(data)), extractor, detector


def test_run_when_delivery_is_visible_passes_data_through_every_step() -> None:
    swing = [(-60, 150), (-10, 150), (20, 150), (60, 160), (90, 170), (150, 170)]
    poses = [make_arm_pose(i, raised, elbow) for i, (raised, elbow) in enumerate(swing)]

    output, extractor, detector = run(poses)

    assert extractor.sources == [FrameExtractionInput(video_path=VIDEO_PATH, capture_fps=240)]
    assert all((frame.image == 200).all() for frame in detector.frames)
    assert output.report.release.frame_index == 4
    check = output.report.arm_action.extension_check
    assert check is not None
    assert check.extension_degrees == pytest.approx(20)
    assert len(output.annotated_video.frames) == len(poses)
    assert not (output.annotated_video.frames[0].image == 200).all()


def test_run_when_poses_are_smoothed_computes_metrics_from_smoothed_poses() -> None:
    raw = [make_arm_pose(index, -90, elbow_degrees=100) for index in range(3)]
    smoothed = [make_arm_pose(index, -90, elbow_degrees=170) for index in range(3)]

    output, _, _ = run(raw, smoothed)

    angles = [angle.angle_degrees for angle in output.report.arm_action.elbow_angles]
    assert angles == pytest.approx([170, 170, 170])


def test_run_when_video_is_slow_motion_smooths_with_capture_fps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[float] = []

    def analyze(_: FakeKeypointSmoother, data: KeypointSmoothingInput) -> KeypointSmoothingOutput:
        seen.append(data.fps)
        return KeypointSmoothingOutput(poses=data.poses)

    monkeypatch.setattr(FakeKeypointSmoother, "analyze", analyze)

    run([make_arm_pose(index, -90) for index in range(3)])

    assert seen == [240]


def test_run_when_arm_never_rises_returns_report_without_release() -> None:
    output, _, _ = run([make_arm_pose(index, -90) for index in range(3)])

    assert output.report.release.frame_index is None
    assert output.report.arm_action.extension_check is None


def test_run_when_nobody_is_found_raises_error() -> None:
    with pytest.raises(AnalysisError, match="No person"):
        run([PoseFrame(frame_index=0)])


def make_full_delivery() -> list[PoseFrame]:
    """Combine a run-up at 240 fps with an arm that is highest in the last frame."""
    run_up = make_run_up(240)
    last = len(run_up) - 1
    return [
        PoseFrame(
            frame_index=pose.frame_index,
            keypoints=pose.keypoints
            | make_arm_pose(
                pose.frame_index, max(-90, 90 - 2 * (last - pose.frame_index))
            ).keypoints,
        )
        for pose in run_up
    ]


def test_run_when_crease_is_marked_reports_run_up_and_no_ball() -> None:
    poses = make_full_delivery()
    ankle_x = poses[-1].keypoints[BowlingArm.RIGHT.front_ankle].x
    crease = PoppingCrease(
        first=ImagePoint(x=ankle_x - 100, y=GROUND_Y - 50),
        second=ImagePoint(x=ankle_x - 100, y=GROUND_Y + 50),
        image_width=400,
        image_height=400,
    )

    report = run(poses, crease=crease)[0].report

    assert report.release.frame_index == poses[-1].frame_index
    assert report.run_up.steps_per_second == pytest.approx(4, rel=0.03)
    assert report.run_up.front_foot_landing is not None
    assert report.no_ball is not None
    assert report.no_ball.verdict is NoBallVerdict.NO_BALL


def test_run_when_crease_is_not_marked_skips_no_ball_check() -> None:
    report = run(make_full_delivery())[0].report

    assert report.no_ball is None
    assert report.run_up.front_foot_landing is not None
