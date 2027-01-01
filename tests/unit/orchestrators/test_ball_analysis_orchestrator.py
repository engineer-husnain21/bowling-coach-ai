import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.analyzers.ball_search_region_analyzer import BallSearchRegionAnalyzer
from app.analyzers.ball_speed_analyzer import BallSpeedAnalyzer
from app.analyzers.ball_trajectory_analyzer import BallTrajectoryAnalyzer
from app.analyzers.keypoint_smoothing_analyzer import KeypointSmoothingAnalyzer
from app.analyzers.pitch_calibration_analyzer import PitchCalibrationAnalyzer
from app.analyzers.pitch_map_analyzer import PitchMapAnalyzer
from app.analyzers.release_frame_analyzer import ReleaseFrameAnalyzer
from app.core.exceptions import AnalysisError, InvalidInputError
from app.orchestrators.ball_analysis_orchestrator import BallAnalysisOrchestrator
from app.preprocessors.base_preprocessor import BasePreprocessor
from app.renderers.ball_trajectory_overlay_renderer import BallTrajectoryOverlayRenderer
from app.renderers.pitch_map_renderer import PitchMapRenderer
from app.schemas.ball import BallDetection, BallFrame
from app.schemas.ball_analysis import BallAnalysisInput, BallAnalysisOutput
from app.schemas.ball_search_region import BallSearchRegion
from app.schemas.frame_extraction import FrameExtractionInput
from app.schemas.pitch_calibration import PitchCorners
from app.schemas.pitch_map import BallLength, BallLine, BatterHand
from app.schemas.pose_frame import BowlingArm, PoseFrame
from app.schemas.video import Video, VideoFrame
from tests.unit.factories import make_video
from tests.unit.view_b_ball import RELEASE_FRAME, Delivery, make_ball_frames
from tests.unit.view_b_bowler import make_arm_poses
from tests.unit.view_b_camera import HEIGHT, WIDTH, make_corners

FPS = 120
FRAME_COUNT = 170
# The fake frames are this much smaller than the simulated camera image, to keep the test fast.
SCALE = 0.25


class FakeFrameExtractor(BasePreprocessor[FrameExtractionInput]):
    def process(self, source: FrameExtractionInput) -> Video:
        size = (round(WIDTH * SCALE), round(HEIGHT * SCALE))
        return make_video(FRAME_COUNT, *size, fps=source.capture_fps or 30)


class FakeStabilizer(BasePreprocessor[Video]):
    def process(self, source: Video) -> Video:
        return source


class FakePoseDetector:
    def __init__(self, poses: list[PoseFrame]) -> None:
        self._poses = poses

    def detect(self, frames: Sequence[VideoFrame]) -> list[PoseFrame]:
        return self._poses


class FakeBallDetector:
    """Returns the simulated ball for the requested frames only."""

    def __init__(self, balls: list[BallFrame]) -> None:
        self._balls = {
            ball.frame_index: [
                BallDetection(
                    x=b.x * SCALE, y=b.y * SCALE, size=b.size * SCALE, confidence=b.confidence
                )
                for b in ball.detections
            ]
            for ball in balls
        }
        self.requested: list[int] = []
        self.region: BallSearchRegion | None = None

    def detect(self, frames: Sequence[VideoFrame], region: BallSearchRegion) -> list[BallFrame]:
        self.region = region
        self.requested = [frame.index for frame in frames]
        return [
            BallFrame(frame_index=index, detections=self._balls.get(index, []))
            for index in self.requested
        ]


def run(
    balls: list[BallFrame],
    poses: list[PoseFrame] | None = None,
    corners: PitchCorners | None = None,
) -> tuple[BallAnalysisOutput, FakeBallDetector]:
    ball_detector = FakeBallDetector(balls)
    orchestrator = BallAnalysisOrchestrator(
        frame_extractor=FakeFrameExtractor(),
        stabilizer=FakeStabilizer(),
        pose_detector=FakePoseDetector(
            make_arm_poses(FPS, RELEASE_FRAME, FRAME_COUNT) if poses is None else poses
        ),
        ball_detector=ball_detector,
        pitch_calibration_analyzer=PitchCalibrationAnalyzer(),
        keypoint_smoothing_analyzer=KeypointSmoothingAnalyzer(0.5, 0.04, 0.12, 2),
        release_frame_analyzer=ReleaseFrameAnalyzer(0.5),
        ball_search_region_analyzer=BallSearchRegionAnalyzer(0.5, 3),
        ball_trajectory_analyzer=BallTrajectoryAnalyzer(),
        ball_speed_analyzer=BallSpeedAnalyzer(release_position_meters=0),
        pitch_map_analyzer=PitchMapAnalyzer(),
        trajectory_renderer=BallTrajectoryOverlayRenderer(),
        pitch_map_renderer=PitchMapRenderer(),
    )
    data = BallAnalysisInput(
        video_path=Path("fake.mp4"),
        arm=BowlingArm.RIGHT,
        batter_hand=BatterHand.RIGHT,
        corners=corners or make_corners(),
        capture_fps=FPS,
    )
    return asyncio.run(orchestrator.run(data)), ball_detector


def test_run_when_delivery_is_visible_measures_speed_and_pitch_map_from_view_b() -> None:
    delivery = Delivery(speed_kmh=115, bounce_x=-0.4, bounce_y=13.5)

    output, ball_detector = run(make_ball_frames(delivery, FPS))

    report = output.report
    assert report.release.frame_index == pytest.approx(RELEASE_FRAME, abs=1)
    assert report.trajectory.bounce is not None
    assert report.speed.average_speed_kmh == pytest.approx(115, rel=0.04)
    assert report.pitch_map.length is BallLength.GOOD
    assert report.pitch_map.line is BallLine.OUTSIDE_OFF
    assert "average speed (release to bounce)" in report.accuracy_note
    assert len(output.annotated_video.frames) == FRAME_COUNT
    assert output.pitch_map_image.size > 0
    assert report.release.frame_index is not None
    assert ball_detector.requested[0] == report.release.frame_index
    assert len(ball_detector.requested) <= 1.2 * FPS + 1
    assert ball_detector.region is not None
    assert ball_detector.region.contains(WIDTH * SCALE / 2, HEIGHT * SCALE / 2)


def test_run_when_no_ball_is_found_reports_release_without_speed() -> None:
    report = run([])[0].report

    assert report.release.frame_index is not None
    assert report.speed.average_speed_kmh is None
    assert report.pitch_map.length is None


def test_run_when_bowler_is_not_found_raises_error() -> None:
    poses = [PoseFrame(frame_index=index) for index in range(FRAME_COUNT)]

    with pytest.raises(AnalysisError, match="No delivery action"):
        run([], poses)


def test_run_when_corners_are_wrong_raises_error_before_detection() -> None:
    corners = make_corners()
    swapped = corners.model_copy(
        update={"bowler_left": corners.bowler_right, "bowler_right": corners.bowler_left}
    )

    with pytest.raises(InvalidInputError, match="left of the right"):
        run([], corners=swapped)
