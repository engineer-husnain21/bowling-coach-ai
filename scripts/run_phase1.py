"""Analyze one local bowling video.

Usage: uv run python scripts/run_phase1.py path/to/video.mp4 --arm right
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from app.analyzers.arm_action_analyzer import ArmActionAnalyzer
from app.analyzers.keypoint_smoothing_analyzer import KeypointSmoothingAnalyzer
from app.analyzers.release_frame_analyzer import ReleaseFrameAnalyzer
from app.core.config import Settings, get_settings
from app.core.exceptions import BowlingCoachError
from app.core.logging import configure_logging, get_logger
from app.detectors.yolo_pose_detector import YoloPoseDetector
from app.orchestrators.bowling_analysis_orchestrator import BowlingAnalysisOrchestrator
from app.preprocessors.frame_extraction_preprocessor import FrameExtractionPreprocessor
from app.preprocessors.video_stabilizer_preprocessor import VideoStabilizerPreprocessor
from app.renderers.skeleton_overlay_renderer import SkeletonOverlayRenderer
from app.repositories.video_repository import VideoRepository
from app.schemas.bowling_analysis import BowlingAnalysisInput, BowlingAnalysisReport
from app.schemas.pose_frame import BowlingArm

logger = get_logger("run_phase1")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze the arm action in one bowling video.")
    parser.add_argument("video", type=Path, help="path to the video file")
    parser.add_argument(
        "--arm",
        type=BowlingArm,
        choices=list(BowlingArm),
        default=BowlingArm.RIGHT,
        help="bowling arm (default: right)",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="where to save results (default: OUTPUTS_DIR)"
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
            settings.pose_model_path, settings.pose_confidence_threshold
        ),
        keypoint_smoothing_analyzer=KeypointSmoothingAnalyzer(
            min_confidence,
            settings.keypoint_max_gap_seconds,
            settings.keypoint_smoothing_window_seconds,
            settings.keypoint_smoothing_polynomial_order,
        ),
        release_frame_analyzer=ReleaseFrameAnalyzer(min_confidence),
        arm_action_analyzer=ArmActionAnalyzer(min_confidence),
        skeleton_renderer=SkeletonOverlayRenderer(min_confidence),
    )


async def analyze_video(
    video: Path,
    arm: BowlingArm,
    orchestrator: BowlingAnalysisOrchestrator,
    repository: VideoRepository,
) -> BowlingAnalysisReport:
    video_path = await repository.get_video_path(video)
    output = await orchestrator.run(BowlingAnalysisInput(video_path=video_path, arm=arm))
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
    logger.info(report.accuracy_note)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    repository = VideoRepository(args.output_dir or settings.outputs_dir)
    try:
        report = asyncio.run(
            analyze_video(args.video, args.arm, build_orchestrator(settings), repository)
        )
    except BowlingCoachError as error:
        logger.error("%s", error)
        return 1
    log_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
