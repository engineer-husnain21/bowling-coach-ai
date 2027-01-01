import cv2
import numpy as np
from numpy.typing import NDArray

from app.analyzers.base_analyzer import BaseAnalyzer
from app.core.exceptions import InvalidInputError
from app.schemas.pitch_calibration import (
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
    PitchCalibration,
    PitchCalibrationInput,
    PitchCorners,
)

# Resizing rounds to whole pixels, so the two shapes may differ slightly.
MAX_ASPECT_RATIO_DIFFERENCE = 0.01

HALF_WIDTH = PITCH_WIDTH_METERS / 2


class PitchCalibrationAnalyzer(BaseAnalyzer[PitchCalibrationInput, PitchCalibration]):
    """Finds the homography from view B pixels to meters on the pitch."""

    def analyze(self, data: PitchCalibrationInput) -> PitchCalibration:
        corners = data.corners
        self._check_view(corners)
        scale_x = data.frame_width / corners.image_width
        scale_y = data.frame_height / corners.image_height
        if abs(scale_x / scale_y - 1) > MAX_ASPECT_RATIO_DIFFERENCE:
            raise InvalidInputError(
                "The pitch corners were marked on an image with a different shape than the video"
            )

        marked = (
            corners.bowler_left,
            corners.bowler_right,
            corners.batter_right,
            corners.batter_left,
        )
        image = np.array([(p.x * scale_x, p.y * scale_y) for p in marked], dtype=np.float32)
        pitch = np.array(
            [
                (-HALF_WIDTH, 0),
                (HALF_WIDTH, 0),
                (HALF_WIDTH, PITCH_LENGTH_METERS),
                (-HALF_WIDTH, PITCH_LENGTH_METERS),
            ],
            dtype=np.float32,
        )
        matrix = np.asarray(cv2.getPerspectiveTransform(image, pitch), dtype=np.float64)
        return PitchCalibration(image_to_pitch=self._to_rows(self._orient(matrix, image)))

    @staticmethod
    def _check_view(corners: PitchCorners) -> None:
        """Reject corners that view B cannot produce, such as corners marked in the wrong order."""
        bowler_left, bowler_right = corners.bowler_left, corners.bowler_right
        batter_left, batter_right = corners.batter_left, corners.batter_right
        if bowler_left.x >= bowler_right.x or batter_left.x >= batter_right.x:
            raise InvalidInputError("Each left pitch corner must be left of the right one")
        if min(bowler_left.y, bowler_right.y) <= max(batter_left.y, batter_right.y):
            raise InvalidInputError(
                "The bowler's end must be lower in the image than the batter's end. "
                "Film from behind the bowler's stumps."
            )
        if bowler_right.x - bowler_left.x <= batter_right.x - batter_left.x:
            raise InvalidInputError(
                "The bowler's end must look wider than the batter's end. "
                "Film from behind the bowler's stumps."
            )

    @staticmethod
    def _orient(matrix: NDArray[np.float64], image: NDArray[np.float32]) -> NDArray[np.float64]:
        """Choose the sign that gives points on the pitch a positive scale."""
        scale = matrix[2] @ np.append(image[0].astype(np.float64), 1.0)
        return matrix if scale > 0 else -matrix

    @staticmethod
    def _to_rows(
        matrix: NDArray[np.float64],
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        first, second, third = ((float(a), float(b), float(c)) for a, b, c in matrix)
        return first, second, third
