import asyncio

from app.analyzers.base_analyzer import BaseAnalyzer
from app.core.exceptions import AnalysisError
from app.core.logging import get_logger
from app.detectors.pose_detector import PoseDetector
from app.preprocessors.base_preprocessor import BasePreprocessor
from app.renderers.skeleton_overlay_renderer import SkeletonOverlayRenderer
from app.schemas.arm_action import ArmActionInput, ArmActionOutput
from app.schemas.bowling_analysis import (
    BowlingAnalysisInput,
    BowlingAnalysisOutput,
    BowlingAnalysisReport,
)
from app.schemas.frame_extraction import FrameExtractionInput
from app.schemas.keypoint_smoothing import KeypointSmoothingInput, KeypointSmoothingOutput
from app.schemas.release_frame import ReleaseFrameInput, ReleaseFrameOutput
from app.schemas.video import Video

logger = get_logger(__name__)


class BowlingAnalysisOrchestrator:
    """Runs the analysis steps in order: read, stabilize, detect, smooth, measure, draw."""

    def __init__(
        self,
        frame_extractor: BasePreprocessor[FrameExtractionInput],
        stabilizer: BasePreprocessor[Video],
        pose_detector: PoseDetector,
        keypoint_smoothing_analyzer: BaseAnalyzer[KeypointSmoothingInput, KeypointSmoothingOutput],
        release_frame_analyzer: BaseAnalyzer[ReleaseFrameInput, ReleaseFrameOutput],
        arm_action_analyzer: BaseAnalyzer[ArmActionInput, ArmActionOutput],
        skeleton_renderer: SkeletonOverlayRenderer,
    ) -> None:
        self._frame_extractor = frame_extractor
        self._stabilizer = stabilizer
        self._pose_detector = pose_detector
        self._keypoint_smoothing_analyzer = keypoint_smoothing_analyzer
        self._release_frame_analyzer = release_frame_analyzer
        self._arm_action_analyzer = arm_action_analyzer
        self._skeleton_renderer = skeleton_renderer

    async def run(self, data: BowlingAnalysisInput) -> BowlingAnalysisOutput:
        """Analyze one delivery. Heavy steps run in a thread so the event loop stays free."""
        logger.info("Reading video")
        video = await asyncio.to_thread(
            self._frame_extractor.process,
            FrameExtractionInput(video_path=data.video_path, capture_fps=data.capture_fps),
        )
        logger.info("Stabilizing %d frames", video.metadata.frame_count)
        video = await asyncio.to_thread(self._stabilizer.process, video)
        logger.info("Detecting pose")
        raw_poses = await asyncio.to_thread(self._pose_detector.detect, video.frames)
        if not any(pose.keypoints for pose in raw_poses):
            raise AnalysisError("No person was found in the video")

        poses = self._keypoint_smoothing_analyzer.analyze(
            KeypointSmoothingInput(poses=raw_poses, fps=video.metadata.fps)
        ).poses
        release = self._release_frame_analyzer.analyze(ReleaseFrameInput(poses=poses, arm=data.arm))
        arm_action = self._arm_action_analyzer.analyze(
            ArmActionInput(poses=poses, arm=data.arm, release_frame_index=release.frame_index)
        )

        logger.info("Drawing overlay")
        annotated_video = await asyncio.to_thread(
            self._skeleton_renderer.render,
            video,
            poses,
            data.arm,
            arm_action.elbow_angles,
            release.frame_index,
        )
        report = BowlingAnalysisReport(
            metadata=video.metadata, arm=data.arm, release=release, arm_action=arm_action
        )
        return BowlingAnalysisOutput(report=report, annotated_video=annotated_video)
