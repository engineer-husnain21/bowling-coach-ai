"""Mark the four pitch corners on a view B video (filmed from behind the bowler's stumps).

Usage: uv run python scripts/pick_pitch_corners.py path/to/video.mp4

Click each corner where the edge of the pitch meets the line of the stumps. The tool then draws
where both sets of stumps should be. If the crosses are not on the real stumps, undo and retry.
"""

import sys
from collections.abc import Sequence

from app.analyzers.pitch_calibration_analyzer import PitchCalibrationAnalyzer
from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_calibration import (
    PITCH_LENGTH_METERS,
    PitchCalibrationInput,
    PitchCorners,
    PitchPoint,
)
from app.schemas.video import Image
from scripts.marking_tool import run_marking_tool
from scripts.point_picker import PointPicker

CORNER_ORDER = ("bowler_left", "bowler_right", "batter_right", "batter_left")
LABELS = (
    "the bowler's end, left corner",
    "the bowler's end, right corner",
    "the batter's end, right corner",
    "the batter's end, left corner",
)
STUMPS = (PitchPoint(x=0, y=0), PitchPoint(x=0, y=PITCH_LENGTH_METERS))


def build_corners(points: list[ImagePoint], image: Image) -> PitchCorners:
    height, width = image.shape[:2]
    named = dict(zip(CORNER_ORDER, points, strict=True))
    return PitchCorners(**named, image_width=width, image_height=height)


def build_picker(image: Image) -> PointPicker:
    def find_stumps(points: list[ImagePoint]) -> list[ImagePoint]:
        """Return where the marked corners place both sets of stumps."""
        height, width = image.shape[:2]
        calibration = PitchCalibrationAnalyzer().analyze(
            PitchCalibrationInput(
                corners=build_corners(points, image), frame_width=width, frame_height=height
            )
        )
        return [pixel for point in STUMPS if (pixel := calibration.to_image(point))]

    return PointPicker(image, LABELS, find_stumps, "Are the crosses on both sets of stumps?")


def main(argv: Sequence[str] | None = None) -> int:
    return run_marking_tool(
        argv,
        description="Mark the pitch corners on a view B video.",
        result_name="pitch_corners",
        build_picker=build_picker,
        build_result=build_corners,
    )


if __name__ == "__main__":
    sys.exit(main())
