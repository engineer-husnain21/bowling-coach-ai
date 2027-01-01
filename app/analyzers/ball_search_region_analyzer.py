import cv2
import numpy as np

from app.analyzers.base_analyzer import BaseAnalyzer
from app.core.exceptions import AnalysisError
from app.schemas.ball_search_region import BallSearchRegion, BallSearchRegionInput
from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_calibration import (
    BALL_RADIUS_METERS,
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
    PitchPoint,
)

# A small ball loses its edge pixels, and motion blur stretches a near one.
MIN_SIZE_FACTOR = 0.4
MAX_SIZE_FACTOR = 2.0


class BallSearchRegionAnalyzer(BaseAnalyzer[BallSearchRegionInput, BallSearchRegion]):
    """Builds the area to search for the ball from the pitch calibration.

    The pitch, widened on both sides, is extended upward to the height a ball can reach. Movement
    elsewhere, such as trees and fielders, is then never looked at.
    """

    def __init__(self, side_margin_meters: float, height_meters: float) -> None:
        self._side_margin_meters = side_margin_meters
        self._height_meters = height_meters

    def analyze(self, data: BallSearchRegionInput) -> BallSearchRegion:
        half_width = PITCH_WIDTH_METERS / 2 + self._side_margin_meters
        points: list[tuple[float, float]] = []
        scales: list[float] = []
        for y in (0.0, PITCH_LENGTH_METERS):
            for x in (-half_width, half_width):
                ground = PitchPoint(x=x, y=y)
                pixel = data.calibration.to_image(ground)
                scale = data.calibration.get_pixels_per_meter(ground)
                if pixel is None or scale is None:
                    raise AnalysisError("The pitch is not fully in front of the camera")
                points += [(pixel.x, pixel.y), (pixel.x, pixel.y - self._height_meters * scale)]
                scales.append(scale)
        limits = (data.frame_width - 1, data.frame_height - 1)
        inside = np.clip(np.array(points), 0, limits).astype(np.float32)
        outline = np.asarray(cv2.convexHull(inside)).reshape(-1, 2).tolist()
        return BallSearchRegion(
            outline=[ImagePoint(x=x, y=y) for x, y in outline],
            min_ball_size=MIN_SIZE_FACTOR * 2 * BALL_RADIUS_METERS * min(scales),
            max_ball_size=MAX_SIZE_FACTOR * 2 * BALL_RADIUS_METERS * max(scales),
        )
