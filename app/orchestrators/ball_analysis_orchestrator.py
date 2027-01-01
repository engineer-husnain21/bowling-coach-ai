import asyncio

from app.analyzers.base_analyzer import BaseAnalyzer
from app.core.exceptions import AnalysisError
from app.core.logging import get_logger
from app.detectors.ball_detector import BallDetector
from app.detectors.pose_detector import PoseDetector
from app.preprocessors.base_preprocessor import BasePreprocessor
from app.renderers.ball_trajectory_overlay_renderer import BallTrajectoryOverlayRenderer
from app.renderers.pitch_map_renderer import PitchMapRenderer
from app.schemas.ball import BallTrajectoryInput, BallTrajectoryOutput
from app.schemas.ball_analysis import BallAnalysisInput, BallAnalysisOutput, BallAnalysisReport
from app.schemas.ball_search_region import BallSearchRegion, BallSearchRegionInput
from app.schemas.ball_speed import BallSpeedInput, BallSpeedOutput
from app.schemas.frame_extraction import FrameExtractionInput
from app.schemas.keypoint_smoothing import KeypointSmoothingInput, KeypointSmoothingOutput
from app.schemas.pitch_calibration import PitchCalibration, PitchCalibrationInput
from app.schemas.pitch_map import PitchMapInput, PitchMapOutput
from app.schemas.release_frame import ReleaseFrameInput, ReleaseFrameOutput
from app.schemas.video import Video

# Even a slow ball has reached the batter by then, so later frames are not searched.
BALL_SEARCH_SECONDS = 1.2

logger = get_logger(__name__)


class BallAnalysisOrchestrator:
    """Runs the view B analysis steps in order: read, calibrate, find release, track ball, draw."""

    def __init__(
        self,
        frame_extractor: BasePreprocessor[FrameExtractionInput],
        stabilizer: BasePreprocessor[Video],
        pose_detector: PoseDetector,
        ball_detector: BallDetector,
        pitch_calibration_analyzer: BaseAnalyzer[PitchCalibrationInput, PitchCalibration],
        keypoint_smoothing_analyzer: BaseAnalyzer[KeypointSmoothingInput, KeypointSmoothingOutput],
        release_frame_analyzer: BaseAnalyzer[ReleaseFrameInput, ReleaseFrameOutput],
        ball_search_region_analyzer: BaseAnalyzer[BallSearchRegionInput, BallSearchRegion],
        ball_trajectory_analyzer: BaseAnalyzer[BallTrajectoryInput, BallTrajectoryOutput],
        ball_speed_analyzer: BaseAnalyzer[BallSpeedInput, BallSpeedOutput],
        pitch_map_analyzer: BaseAnalyzer[PitchMapInput, PitchMapOutput],
        trajectory_renderer: BallTrajectoryOverlayRenderer,
        pitch_map_renderer: PitchMapRenderer,
    ) -> None:
        self._frame_extractor = frame_extractor
        self._stabilizer = stabilizer
        self._pose_detector = pose_detector
        self._ball_detector = ball_detector
        self._pitch_calibration_analyzer = pitch_calibration_analyzer
        self._keypoint_smoothing_analyzer = keypoint_smoothing_analyzer
        self._release_frame_analyzer = release_frame_analyzer
        self._ball_search_region_analyzer = ball_search_region_analyzer
        self._ball_trajectory_analyzer = ball_trajectory_analyzer
        self._ball_speed_analyzer = ball_speed_analyzer
        self._pitch_map_analyzer = pitch_map_analyzer
        self._trajectory_renderer = trajectory_renderer
        self._pitch_map_renderer = pitch_map_renderer

    async def run(self, data: BallAnalysisInput) -> BallAnalysisOutput:
        """Analyze one delivery. Heavy steps run in a thread so the event loop stays free."""
        logger.info("Reading video")
        video = await asyncio.to_thread(
            self._frame_extractor.process,
            FrameExtractionInput(video_path=data.video_path, capture_fps=data.capture_fps),
        )
        metadata = video.metadata
        # Done before the slow steps, so wrongly marked corners are reported at once.
        calibration = self._pitch_calibration_analyzer.analyze(
            PitchCalibrationInput(
                corners=data.corners, frame_width=metadata.width, frame_height=metadata.height
            )
        )
        region = self._ball_search_region_analyzer.analyze(
            BallSearchRegionInput(
                calibration=calibration, frame_width=metadata.width, frame_height=metadata.height
            )
        )
        logger.info("Stabilizing %d frames", metadata.frame_count)
        video = await asyncio.to_thread(self._stabilizer.process, video)

        release_frame = await self._find_release(data, video)
        trajectory = await self._track_ball(video, release_frame, region)
        speed = self._ball_speed_analyzer.analyze(
            BallSpeedInput(
                release_frame_index=release_frame,
                bounce=trajectory.bounce,
                calibration=calibration,
                fps=metadata.fps,
            )
        )
        pitch_map = self._pitch_map_analyzer.analyze(
            PitchMapInput(
                bounce=trajectory.bounce, calibration=calibration, batter_hand=data.batter_hand
            )
        )

        logger.info("Drawing overlay and pitch map")
        annotated_video = await asyncio.to_thread(
            self._trajectory_renderer.render, video, trajectory, speed, release_frame
        )
        return BallAnalysisOutput(
            report=BallAnalysisReport(
                metadata=metadata,
                arm=data.arm,
                release=ReleaseFrameOutput(frame_index=release_frame),
                trajectory=trajectory,
                speed=speed,
                pitch_map=pitch_map,
            ),
            annotated_video=annotated_video,
            pitch_map_image=self._pitch_map_renderer.render(pitch_map),
        )

    async def _find_release(self, data: BallAnalysisInput, video: Video) -> int:
        logger.info("Detecting pose")
        raw_poses = await asyncio.to_thread(self._pose_detector.detect, video.frames)
        poses = self._keypoint_smoothing_analyzer.analyze(
            KeypointSmoothingInput(poses=raw_poses, fps=video.metadata.fps)
        ).poses
        release = self._release_frame_analyzer.analyze(ReleaseFrameInput(poses=poses, arm=data.arm))
        if release.frame_index is None:
            raise AnalysisError(
                "No delivery action found in view B. "
                "Check the bowling arm and that the bowler is fully in view at release."
            )
        return release.frame_index

    async def _track_ball(
        self, video: Video, release_frame: int, region: BallSearchRegion
    ) -> BallTrajectoryOutput:
        """Search for the ball only while it is in flight, because detection is slow."""
        last_frame = release_frame + BALL_SEARCH_SECONDS * video.metadata.fps
        flight = [frame for frame in video.frames if release_frame <= frame.index <= last_frame]
        logger.info("Detecting ball in %d frames after release", len(flight))
        balls = await asyncio.to_thread(self._ball_detector.detect, flight, region)
        return self._ball_trajectory_analyzer.analyze(
            BallTrajectoryInput(
                frames=balls, fps=video.metadata.fps, frame_height=video.metadata.height
            )
        )
