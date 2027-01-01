from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from app.core.exceptions import DetectionError
from app.core.logging import get_logger
from app.detectors.white_filter import WhiteFilter
from app.schemas.ball import BallDetection, BallFrame
from app.schemas.ball_search_region import BallSearchRegion
from app.schemas.video import Image, VideoFrame

BACKGROUND_SAMPLES = 31
MIN_FRAMES = 5

# A pixel that flickers by itself, such as a leaf, must change more than it does in most frames.
# The ball crosses a pixel in far fewer frames than the rest of this percentile.
FLICKER_PERCENTILE = 85
FLICKER_FACTOR = 1.5

MAX_ASPECT_RATIO = 3.5
MIN_FILL = 0.4
MAX_DETECTIONS_PER_FRAME = 30

Mask = NDArray[np.uint8]
Pixels = NDArray[np.int16]

logger = get_logger(__name__)


class MotionBallDetector:
    """Ball detector for a still camera: finds small, compact moving things.

    It needs no trained model and sees balls of only a few pixels. It also reports other small
    movements, which the trajectory analyzer removes.
    """

    def __init__(self, min_difference: int, white_filter: WhiteFilter | None) -> None:
        self._min_difference = min_difference
        self._white_filter = white_filter

    def detect(self, frames: Sequence[VideoFrame], region: BallSearchRegion) -> list[BallFrame]:
        if not frames:
            return []
        if len(frames) < MIN_FRAMES:
            raise DetectionError(f"Motion detection needs at least {MIN_FRAMES} frames")
        outline = np.array([(point.x, point.y) for point in region.outline])
        left, top = np.floor(outline.min(axis=0)).astype(int).tolist()
        right, bottom = (np.ceil(outline.max(axis=0)).astype(int) + 1).tolist()
        window = (slice(top, bottom), slice(left, right))
        crops = [frame.image[window] for frame in frames]
        inside = np.zeros(crops[0].shape[:2], dtype=np.uint8)
        cv2.fillPoly(inside, [np.round(outline - (left, top)).astype(np.int32)], 255)

        background, threshold = self._learn_background(crops)
        results = []
        for frame, crop in zip(frames, crops, strict=True):
            difference = np.abs(crop.astype(np.int16) - background).max(axis=2)
            moving = np.where((difference > threshold) & (inside > 0), 255, 0).astype(np.uint8)
            balls = self._find_balls(crop, moving, difference, region)
            results.append(
                BallFrame(
                    frame_index=frame.index,
                    detections=[
                        ball.model_copy(update={"x": ball.x + left, "y": ball.y + top})
                        for ball in balls
                    ],
                )
            )
        found = sum(1 for result in results if result.detections)
        logger.info("Found small moving objects in %d of %d frames", found, len(results))
        return results

    def _learn_background(self, crops: list[Image]) -> tuple[Pixels, Pixels]:
        """Return the usual color of each pixel, and the change that counts as movement there."""
        positions = np.linspace(0, len(crops) - 1, min(len(crops), BACKGROUND_SAMPLES))
        samples = np.stack([crops[round(position)] for position in positions]).astype(np.int16)
        # Partitioning finds one rank only, which is much faster than a full median or percentile.
        middle = len(samples) // 2
        background = np.partition(samples, middle, axis=0)[middle]
        changes = np.abs(samples - background).max(axis=3)
        rank = round((len(samples) - 1) * FLICKER_PERCENTILE / 100)
        flicker = np.partition(changes, rank, axis=0)[rank]
        threshold = np.maximum(FLICKER_FACTOR * flicker, self._min_difference).astype(np.int16)
        # Leaves move, so a pixel next to a flickering one can change just as much.
        return background, np.asarray(cv2.dilate(threshold, np.ones((5, 5), np.uint8)), np.int16)

    def _find_balls(
        self, crop: Image, moving: Mask, difference: Pixels, region: BallSearchRegion
    ) -> list[BallDetection]:
        _, components, stats, _ = cv2.connectedComponentsWithStats(moving, connectivity=8)
        labels = np.asarray(components, dtype=np.int32)
        sizes = 2 * np.sqrt(stats[:, cv2.CC_STAT_AREA] / np.pi)
        sizes[0] = 0  # Label 0 is the background.
        near_large = self._get_area_near_large_objects(labels, sizes > region.max_ball_size, region)
        balls: list[BallDetection] = []
        is_ball_size = (sizes >= region.min_ball_size) & (sizes <= region.max_ball_size)
        for label in np.flatnonzero(is_ball_size):
            x, y, width, height, area = stats[label].tolist()
            is_compact = (
                max(width, height) <= MAX_ASPECT_RATIO * min(width, height)
                and area >= MIN_FILL * width * height
            )
            if not is_compact:
                continue
            box = (slice(y, y + height), slice(x, x + width))
            pixels = labels[box] == label
            if near_large[box][pixels].any():
                continue
            if self._white_filter is not None and not self._white_filter.accepts(crop[box][pixels]):
                continue
            weights = np.where(pixels, difference[box], 0).astype(np.float64)
            rows, columns = np.indices(weights.shape)
            strength = float(weights.sum() / area) / 255
            balls.append(
                BallDetection(
                    x=x + float((weights * columns).sum() / weights.sum()),
                    y=y + float((weights * rows).sum() / weights.sum()),
                    size=float(sizes[label]),
                    confidence=0.5 + 0.5 * strength,
                )
            )
        balls.sort(key=lambda ball: ball.confidence, reverse=True)
        return balls[:MAX_DETECTIONS_PER_FRAME]

    @staticmethod
    def _get_area_near_large_objects(
        labels: NDArray[np.int32], is_large: NDArray[np.bool_], region: BallSearchRegion
    ) -> Mask:
        """Return where small parts are more likely a hand or foot of a moving person."""
        large = np.where(is_large[labels], 255, 0).astype(np.uint8)
        reach = 2 * max(1, round(region.max_ball_size / 4)) + 1
        return np.asarray(cv2.dilate(large, np.ones((reach, reach), np.uint8)), dtype=np.uint8)
