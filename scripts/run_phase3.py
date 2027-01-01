"""Analyze one view B video: filmed from behind the bowler's stumps, with the whole pitch visible.

Usage: uv run python scripts/run_phase3.py path/to/video.mp4 --arm right --batter right

Run pick_pitch_corners.py on the video first.
Add --capture-fps 240 for slow-motion videos whose file says 30 fps.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from app.analyzers.ball_search_region_analyzer import BallSearchRegionAnalyzer
from app.analyzers.ball_speed_analyzer import BallSpeedAnalyzer
from app.analyzers.ball_trajectory_analyzer import BallTrajectoryAnalyzer
from app.analyzers.pitch_calibration_analyzer import PitchCalibrationAnalyzer
from app.analyzers.pitch_map_analyzer import PitchMapAnalyzer
from app.analyzers.release_frame_analyzer import ReleaseFrameAnalyzer
from app.core.config import Settings, get_settings
from app.core.exceptions import BowlingCoachError, NotFoundError
from app.core.logging import configure_logging, get_logger
from app.detectors.ball_detector import BallDetector
from app.detectors.motion_ball_detector import MotionBallDetector
from app.detectors.person_tracker import BowlerChoice
from app.detectors.white_filter import WhiteFilter
from app.detectors.yolo_ball_detector import YoloBallDetector
from app.orchestrators.ball_analysis_orchestrator import BallAnalysisOrchestrator
from app.preprocessors.video_stabilizer_preprocessor import VideoStabilizerPreprocessor
from app.renderers.ball_trajectory_overlay_renderer import BallTrajectoryOverlayRenderer
from app.renderers.pitch_map_renderer import PitchMapRenderer, format_name
from app.repositories.video_repository import VideoRepository
from app.schemas.ball_analysis import BallAnalysisInput, BallAnalysisReport
from app.schemas.pitch_calibration import PitchCorners
from app.schemas.pitch_map import BatterHand
from scripts.cli_arguments import add_common_arguments
from scripts.components import (
    build_frame_extractor,
    build_keypoint_smoother,
    build_pose_detector,
)

logger = get_logger("run_phase3")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the average speed (release to bounce) and pitch map in a view B video."
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--batter",
        type=BatterHand,
        choices=list(BatterHand),
        default=BatterHand.RIGHT,
        help="the batter's hand, which decides the off and leg side (default: right)",
    )
    parser.add_argument(
        "--corners",
        type=Path,
        help="pitch corners file (default: the one pick_pitch_corners.py saved for this video)",
    )
    return parser.parse_args(argv)


def build_ball_detector(settings: Settings) -> BallDetector:
    if settings.ball_detector == "yolo":
        return YoloBallDetector(
            settings.ball_model_path,
            settings.ball_confidence_threshold,
            settings.ball_image_size,
            settings.ball_class_id,
        )
    white_filter = WhiteFilter(
        settings.ball_white_max_saturation, settings.ball_white_min_brightness
    )
    return MotionBallDetector(
        settings.ball_motion_min_difference, white_filter if settings.ball_white_filter else None
    )


def build_orchestrator(settings: Settings) -> BallAnalysisOrchestrator:
    return BallAnalysisOrchestrator(
        frame_extractor=build_frame_extractor(settings),
        stabilizer=VideoStabilizerPreprocessor(settings.stabilizer_smoothing_seconds),
        pose_detector=build_pose_detector(settings, BowlerChoice.LARGEST),
        ball_detector=build_ball_detector(settings),
        pitch_calibration_analyzer=PitchCalibrationAnalyzer(),
        keypoint_smoothing_analyzer=build_keypoint_smoother(settings),
        release_frame_analyzer=ReleaseFrameAnalyzer(settings.min_keypoint_confidence),
        ball_search_region_analyzer=BallSearchRegionAnalyzer(
            settings.ball_region_side_meters, settings.ball_region_height_meters
        ),
        ball_trajectory_analyzer=BallTrajectoryAnalyzer(),
        ball_speed_analyzer=BallSpeedAnalyzer(settings.release_position_meters),
        pitch_map_analyzer=PitchMapAnalyzer(),
        trajectory_renderer=BallTrajectoryOverlayRenderer(),
        pitch_map_renderer=PitchMapRenderer(),
    )


async def analyze_video(
    args: argparse.Namespace,
    settings: Settings,
    orchestrator: BallAnalysisOrchestrator,
    repository: VideoRepository,
) -> BallAnalysisReport:
    video_path = await repository.get_video_path(args.video)
    name = video_path.stem
    corners = await repository.find_marks(args.corners, f"{name}_pitch_corners", PitchCorners)
    if corners is None:
        raise NotFoundError("Mark the pitch first: run pick_pitch_corners.py on this video")
    output = await orchestrator.run(
        BallAnalysisInput(
            video_path=video_path,
            arm=args.arm,
            batter_hand=args.batter,
            corners=corners,
            capture_fps=args.capture_fps or settings.capture_fps,
        )
    )
    saved = (
        await repository.save_video(output.annotated_video, f"{name}_ball"),
        await repository.save_image(output.pitch_map_image, f"{name}_pitch_map"),
        await repository.save_report(output.report, f"{name}_ball_report"),
    )
    logger.info("Saved %s, %s and %s", *saved)
    return output.report


def log_summary(report: BallAnalysisReport) -> None:
    logger.info("Estimated release: frame %s", report.release.frame_index)
    if not report.trajectory.positions:
        logger.warning(
            "The ball was not found. Check that the camera was still and that the ball is white, "
            "or change the BALL_ settings."
        )
        return
    bounce = report.trajectory.bounce
    if bounce is None:
        logger.warning("No bounce was found, so there is no speed or pitch map.")
        return
    logger.info("Bounce: frame %d", bounce.frame_index)

    speed = report.speed
    if speed.average_speed_kmh is None:
        logger.warning("The %s could not be measured.", speed.label)
    elif speed.is_plausible:
        logger.info("%s: %.0f km/h", speed.label.capitalize(), speed.average_speed_kmh)
    else:
        logger.warning(
            "Measured %.0f km/h %s, which is not realistic. Check --capture-fps and the ball path.",
            speed.average_speed_kmh,
            speed.label,
        )

    pitch_map = report.pitch_map
    if pitch_map.length is None or pitch_map.line is None:
        logger.warning("The bounce point is not on the pitch. Check the ball path and corners.")
    else:
        logger.info(
            "Pitch map: %s, %s, %.1f m from the batter's stumps",
            format_name(pitch_map.length),
            format_name(pitch_map.line).lower(),
            pitch_map.meters_from_batter_stumps,
        )
    logger.info(report.accuracy_note)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    repository = VideoRepository(args.output_dir or settings.outputs_dir)
    try:
        report = asyncio.run(
            analyze_video(args, settings, build_orchestrator(settings), repository)
        )
    except BowlingCoachError as error:
        logger.error("%s", error)
        return 1
    log_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
