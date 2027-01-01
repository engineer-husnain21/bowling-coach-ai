import cv2
import numpy as np
from numpy.typing import NDArray

# Blur mixes the edge of a small ball with the background, so only its core must be white.
MIN_WHITE_SHARE = 0.25


class WhiteFilter:
    """Accepts objects with the color of a white ball: little saturation and high brightness."""

    def __init__(self, max_saturation: int, min_brightness: int) -> None:
        self._max_saturation = max_saturation
        self._min_brightness = min_brightness

    def accepts(self, pixels: NDArray[np.uint8]) -> bool:
        """Check the BGR pixels (n, 3) of one object. Both limits use the 0 to 255 HSV scale."""
        hsv = np.asarray(cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV)).reshape(-1, 3)
        is_white = (hsv[:, 1] <= self._max_saturation) & (hsv[:, 2] >= self._min_brightness)
        return bool(is_white.mean() >= MIN_WHITE_SHARE)
