import math

import cv2
import numpy as np
from numpy.typing import NDArray

from app.preprocessors.base_preprocessor import BasePreprocessor
from app.schemas.video import Image, Video, VideoFrame

MAX_CORNERS = 300
CORNER_QUALITY = 0.01
MIN_CORNER_DISTANCE = 10
MIN_TRACKED_POINTS = 10

Matrix = NDArray[np.float64]


class VideoStabilizerPreprocessor(BasePreprocessor[Video]):
    """Removes handheld shake but keeps slow, intentional camera movement.

    Camera motion is measured with optical flow, smoothed over time, and each frame is moved
    onto the smoothed path. Only shift, rotation and uniform scale are used, so the body angles
    measured later are not distorted.
    """

    def __init__(self, smoothing_seconds: float) -> None:
        """Average the camera path over `smoothing_seconds` before and after each frame."""
        self._smoothing_seconds = smoothing_seconds

    def process(self, source: Video) -> Video:
        motions = self._measure_motions(source.frames)
        path = np.array([self._to_parameters(motion) for motion in motions])
        path[:, 2] = np.unwrap(path[:, 2])
        smooth_path = self._smooth(path, round(self._smoothing_seconds * source.metadata.fps))

        frames = [
            VideoFrame(
                index=frame.index,
                image=self._warp(frame.image, self._to_matrix(target) @ np.linalg.inv(motion)),
            )
            for frame, motion, target in zip(source.frames, motions, smooth_path, strict=True)
        ]
        return Video(metadata=source.metadata, frames=frames)

    def _measure_motions(self, frames: list[VideoFrame]) -> list[Matrix]:
        """Return, for each frame, the transform from first-frame to that frame's coordinates."""
        motions: list[Matrix] = [np.eye(3)]
        previous = self._to_gray(frames[0].image)
        for frame in frames[1:]:
            current = self._to_gray(frame.image)
            motions.append(self._estimate_step(previous, current) @ motions[-1])
            previous = current
        return motions

    def _estimate_step(self, previous: Image, current: Image) -> Matrix:
        """Estimate camera motion between two frames, or no motion when tracking fails."""
        corners = cv2.goodFeaturesToTrack(
            previous, MAX_CORNERS, CORNER_QUALITY, MIN_CORNER_DISTANCE
        )
        if corners is None or len(corners) < MIN_TRACKED_POINTS:
            return np.eye(3)
        moved, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, corners, np.empty_like(corners)
        )
        is_tracked = status.ravel() == 1
        if np.count_nonzero(is_tracked) < MIN_TRACKED_POINTS:
            return np.eye(3)
        # RANSAC treats the moving bowler as outliers, so the background sets the motion.
        affine, _ = cv2.estimateAffinePartial2D(
            corners[is_tracked], moved[is_tracked], method=cv2.RANSAC
        )
        if affine is None:
            return np.eye(3)
        return np.vstack([affine, [0.0, 0.0, 1.0]])

    @staticmethod
    def _smooth(path: Matrix, max_radius: int) -> Matrix:
        """Average each point with its neighbours, using a smaller window near both ends."""
        last = len(path) - 1
        smoothed = np.empty_like(path)
        for index in range(len(path)):
            radius = min(max_radius, index, last - index)
            smoothed[index] = path[index - radius : index + radius + 1].mean(axis=0)
        return smoothed

    @staticmethod
    def _to_gray(image: Image) -> Image:
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)

    @staticmethod
    def _to_parameters(matrix: Matrix) -> tuple[float, float, float, float]:
        """Split a transform into x shift, y shift, rotation and log scale."""
        cosine, sine = matrix[0, 0], matrix[1, 0]
        return (
            float(matrix[0, 2]),
            float(matrix[1, 2]),
            math.atan2(sine, cosine),
            math.log(math.hypot(cosine, sine)),
        )

    @staticmethod
    def _to_matrix(parameters: NDArray[np.float64]) -> Matrix:
        shift_x, shift_y, rotation, log_scale = parameters
        cosine = math.exp(log_scale) * math.cos(rotation)
        sine = math.exp(log_scale) * math.sin(rotation)
        return np.array([[cosine, -sine, shift_x], [sine, cosine, shift_y], [0.0, 0.0, 1.0]])

    @staticmethod
    def _warp(image: Image, matrix: Matrix) -> Image:
        height, width = image.shape[:2]
        warped = cv2.warpAffine(image, matrix[:2], (width, height), borderMode=cv2.BORDER_REPLICATE)
        return np.asarray(warped, dtype=np.uint8)
