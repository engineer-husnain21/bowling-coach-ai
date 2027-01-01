"""Analyze one view A video: filmed side-on, level with the bowling crease.

Usage: uv run python scripts/run_phase1.py path/to/video.mp4 --arm right

Add --capture-fps 240 for slow-motion videos whose file says 30 fps.
Run pick_popping_crease.py on the video first to include the no-ball check.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from app.analyzers.arm_action_analyzer import ArmActionAnalyzer
from app.analyzers.keypoint_smoothing_analyzer import KeypointSmoothingAnalyzer
from app.analyzers.no_ball_analyzer import NoBallAnalyzer
from app.analyzers.release_frame_analyzer import ReleaseFrameAnalyzer
from app.analyzers.run_up_analyzer import RunUpAnalyzer
from app.core.config import Settings, get_settings
from app.core.exceptions import BowlingCoachError
from app.core.logging import configure_logging, get_logger
from app.detectors.person_tracker import BowlerChoice
from app.detectors.yolo_pose_detector import YoloPoseDetector
from app.orchestrators.bowling_analysis_orchestrator import BowlingAnalysisOrchestrator
from app.preprocessors.frame_extraction_preprocessor import FrameExtractionPreprocessor
from app.preprocessors.video_stabilizer_preprocessor import VideoStabilizerPreprocessor
from app.renderers.skeleton_overlay_renderer import SkeletonOverlayRenderer
from app.repositories.video_repository import VideoRepository
from app.schemas.bowling_analysis import BowlingAnalysisInput, BowlingAnalysisReport
from app.schemas.no_ball import NoBallVerdict, PoppingCrease
from scripts.cli_arguments import add_common_arguments, parse_positive_number

logger = get_logger("run_phase1")

VERDICT_TEXT = {
    NoBallVerdict.LEGAL: "legal",
    NoBallVerdict.NO_BALL: "no-ball",
    NoBallVerdict.TOO_CLOSE_TO_CALL: "too close to call",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze the bowling action in a view A video.")
    add_common_arguments(parser)
    parser.add_argument(
        "--crease",
        type=Path,
        help="popping crease file (default: the one pick_popping_crease.py saved for this video)",
    )
    parser.add_argument(
        "--bowler-height",
        type=parse_positive_number,
        metavar="CM",
        help="bowler's height in cm (default: BOWLER_HEIGHT_CM)",
    )
    return parser.parse_args(argv)


def build_orchestrator(settings: Settings) -> BowlingAnalysisOrchestrator:
    min_confidence = settings.min_keypoint_confidence
    return BowlingAnalysisOrchestrator(
        frame_extractor=FrameExtractionPreprocessor(
            settings.max_frame_side, settings.max_frame_count
        ),
        stabilizer=VideoStabilizerPreprocessor(settings.stabilizer_smoothing_seconds),
        pose_detector=YoloPoseDetector(
            settings.pose_model_path,
            settings.pose_confidence_threshold,
            BowlerChoice.MOST_MOVEMENT,
        ),
        keypoint_smoothing_analyzer=KeypointSmoothingAnalyzer(
            min_confidence,
            settings.keypoint_max_gap_seconds,
            settings.keypoint_smoothing_window_seconds,
            settings.keypoint_smoothing_polynomial_order,
        ),
        release_frame_analyzer=ReleaseFrameAnalyzer(min_confidence),
        arm_action_analyzer=ArmActionAnalyzer(min_confidence),
        run_up_analyzer=RunUpAnalyzer(min_confidence),
        no_ball_analyzer=NoBallAnalyzer(min_confidence, settings.no_ball_margin_cm),
        skeleton_renderer=SkeletonOverlayRenderer(min_confidence),
    )


async def analyze_video(
    args: argparse.Namespace,
    settings: Settings,
    orchestrator: BowlingAnalysisOrchestrator,
    repository: VideoRepository,
) -> BowlingAnalysisReport:
    video_path = await repository.get_video_path(args.video)
    crease = await repository.find_marks(
        args.crease, f"{video_path.stem}_popping_crease", PoppingCrease
    )
    output = await orchestrator.run(
        BowlingAnalysisInput(
            video_path=video_path,
            arm=args.arm,
            capture_fps=args.capture_fps or settings.capture_fps,
            bowler_height_cm=args.bowler_height or settings.bowler_height_cm,
            popping_crease=crease,
        )
    )
    saved_video = await repository.save_video(
        output.annotated_video, f"{video_path.stem}_annotated"
    )
    saved_report = await repository.save_report(output.report, f"{video_path.stem}_report")
    logger.info("Saved %s and %s", saved_video, saved_report)
    return output.report


def log_summary(report: BowlingAnalysisReport) -> None:
    release_frame = report.release.frame_index
    if release_frame is None:
        logger.warning("No delivery action found. Check --arm and that the full action is visible.")
        return
    logger.info(
        "Estimated release: frame %d (%.2f s)", release_frame, release_frame / report.metadata.fps
    )
    check = report.arm_action.extension_check
    if check is None:
        logger.warning("Elbow extension could not be measured: the arm was not clearly visible.")
    else:
        logger.info(
            "Estimated elbow extension: %.1f deg, %s the %.0f deg limit",
            check.extension_degrees,
            "within" if check.is_within_limit else "above",
            check.limit_degrees,
        )
    log_run_up(report)
    log_no_ball(report)
    logger.info(report.accuracy_note)


def log_run_up(report: BowlingAnalysisReport) -> None:
    run_up = report.run_up
    if run_up.steps_per_second is None:
        logger.warning("Run-up rhythm could not be measured: too few steps were visible.")
    elif run_up.step_time_variation_percent is None:
        logger.info("Run-up: %.1f steps per second", run_up.steps_per_second)
    else:
        logger.info(
            "Run-up: %.1f steps per second, step time varies by %.0f%%",
            run_up.steps_per_second,
            run_up.step_time_variation_percent,
        )
    landing = run_up.front_foot_landing
    if landing is None:
        logger.warning("Front foot landing was not clearly visible.")
    else:
        logger.info(
            "Front foot landing: frame %d, %.2f s before release",
            landing.frame_index,
            landing.seconds_before_release,
        )


def log_no_ball(report: BowlingAnalysisReport) -> None:
    result = report.no_ball
    if result is None:
        logger.info("No-ball check skipped: mark the crease with pick_popping_crease.py first.")
    elif result.verdict is None or result.ankle_past_crease_cm is None:
        logger.warning("No-ball check not possible: the landing or the legs were not visible.")
    else:
        logger.info(
            "Front foot check: %s (ankle %.0f cm %s the popping crease, margin %.0f cm)",
            VERDICT_TEXT[result.verdict],
            abs(result.ankle_past_crease_cm),
            "past" if result.ankle_past_crease_cm > 0 else "behind",
            result.margin_cm,
        )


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
