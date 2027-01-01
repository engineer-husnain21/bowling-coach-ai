import numpy as np
from numpy.typing import NDArray

from app.analyzers.base_analyzer import BaseAnalyzer
from app.schemas.keypoint_smoothing import KeypointSmoothingInput, KeypointSmoothingOutput
from app.schemas.pose_frame import Keypoint, KeypointName, PoseFrame

Array = NDArray[np.float64]


class KeypointSmoothingAnalyzer(BaseAnalyzer[KeypointSmoothingInput, KeypointSmoothingOutput]):
    """Cleans the path of each keypoint before any angle is computed from it.

    Keypoints below the confidence limit are dropped, short gaps are interpolated, and the rest
    is smoothed with a Savitzky-Golay filter. That filter has no lag, so events such as release
    stay in the same frame. Durations are in seconds so they suit any frame rate.
    """

    def __init__(
        self,
        min_keypoint_confidence: float,
        max_gap_seconds: float,
        window_seconds: float,
        polynomial_order: int,
    ) -> None:
        self._min_keypoint_confidence = min_keypoint_confidence
        self._max_gap_seconds = max_gap_seconds
        self._window_seconds = window_seconds
        self._polynomial_order = polynomial_order

    def analyze(self, data: KeypointSmoothingInput) -> KeypointSmoothingOutput:
        max_gap = round(self._max_gap_seconds * data.fps)
        window = self._get_window(data.fps)
        poses = [PoseFrame(frame_index=pose.frame_index) for pose in data.poses]
        for name in KeypointName:
            for start, track in self._get_tracks(data.poses, name, max_gap):
                track[:, :2] = self._smooth(track[:, :2], window)
                for pose, (x, y, confidence) in zip(poses[start:], track.tolist(), strict=False):
                    pose.keypoints[name] = Keypoint(x=x, y=y, confidence=confidence)
        return KeypointSmoothingOutput(poses=poses)

    def _get_window(self, fps: float) -> int:
        """Return the window in frames: odd, and long enough for the filter to have an effect."""
        half = max(round(self._window_seconds * fps / 2), self._polynomial_order // 2 + 1)
        return 2 * half + 1

    def _get_tracks(
        self, poses: list[PoseFrame], name: KeypointName, max_gap: int
    ) -> list[tuple[int, Array]]:
        """Return unbroken tracks as (first position, rows of x, y, confidence).

        Gaps of up to `max_gap` frames are filled. Longer ones split the path into two tracks.
        """
        positions: list[int] = []
        rows: list[tuple[float, float, float]] = []
        for position, pose in enumerate(poses):
            keypoint = pose.get_confident(name, self._min_keypoint_confidence)
            if keypoint is not None:
                positions.append(position)
                rows.append((keypoint.x, keypoint.y, keypoint.confidence))
        if not positions:
            return []
        known, values = np.array(positions), np.array(rows)
        splits = np.flatnonzero(np.diff(known) > max_gap + 1) + 1
        return [
            (int(part[0]), self._fill_gaps(part, part_values))
            for part, part_values in zip(
                np.split(known, splits), np.split(values, splits), strict=True
            )
        ]

    @staticmethod
    def _fill_gaps(known: NDArray[np.int_], values: Array) -> Array:
        """Return one row per frame, with the missing rows interpolated.

        Positions follow a cubic through the two known points on each side, because a bowling arm
        moves along an arc. Near the ends of a track a straight line is used. Confidence is the
        lower of the two neighbours.
        """
        first = known[0]
        filled = np.empty((known[-1] - first + 1, 3))
        filled[known - first] = values
        for left in np.flatnonzero(np.diff(known) > 1):
            has_two_per_side = left >= 1 and left + 2 < len(known)
            support = slice(left - 1, left + 3) if has_two_per_side else slice(left, left + 2)
            missing = np.arange(known[left] + 1, known[left + 1])
            origin = known[left]
            degree = 3 if has_two_per_side else 1
            curve = np.polynomial.polynomial.polyfit(
                known[support] - origin, values[support, :2], degree
            )
            path = np.polynomial.polynomial.polyval(missing - origin, curve)
            filled[missing - first, :2] = path.T
            filled[missing - first, 2] = values[left : left + 2, 2].min()
        return filled

    def _smooth(self, points: Array, window: int) -> Array:
        """Apply a Savitzky-Golay filter: fit a polynomial around each point and evaluate it there.

        Tracks shorter than the window use a shorter one. Near the ends the window stops moving, so
        every point is fitted on the same number of neighbours.
        """
        count = len(points)
        window = min(window, count)
        if window <= self._polynomial_order + 1:
            return points
        powers = np.arange(self._polynomial_order + 1)
        offsets = np.arange(window)[:, None] - window // 2
        basis = offsets.astype(np.float64) ** powers
        weights = basis @ np.linalg.pinv(basis)
        smoothed = np.empty_like(points)
        for index in range(count):
            start = min(max(index - window // 2, 0), count - window)
            smoothed[index] = weights[index - start] @ points[start : start + window]
        return smoothed
