"""Building blocks that the analysis scripts share."""

from app.analyzers.keypoint_smoothing_analyzer import KeypointSmoothingAnalyzer
from app.core.config import Settings
from app.detectors.person_tracker import BowlerChoice
from app.detectors.yolo_pose_detector import YoloPoseDetector
from app.preprocessors.frame_extraction_preprocessor import FrameExtractionPreprocessor


def build_frame_extractor(settings: Settings) -> FrameExtractionPreprocessor:
    return FrameExtractionPreprocessor(settings.max_frame_side, settings.max_frame_count)


def build_pose_detector(settings: Settings, bowler_choice: BowlerChoice) -> YoloPoseDetector:
    return YoloPoseDetector(
        settings.pose_model_path, settings.pose_confidence_threshold, bowler_choice
    )


def build_keypoint_smoother(settings: Settings) -> KeypointSmoothingAnalyzer:
    return KeypointSmoothingAnalyzer(
        settings.min_keypoint_confidence,
        settings.keypoint_max_gap_seconds,
        settings.keypoint_smoothing_window_seconds,
        settings.keypoint_smoothing_polynomial_order,
    )
