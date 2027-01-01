from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

MIN_DETECTIONS = 6
MIN_TRACK_SECONDS = 0.15

# As a fraction of the frame height.
MIN_TRAVEL = 0.04

# The ball gets smaller as it flies away from the camera. This is how fast its distance grows,
# as a share of the first distance per second. A running bowler stays below it.
MIN_DISTANCE_GROWTH = 1.0

# How much further away the ball must be at the end, also as a share of the first distance. A
# swinging hand can change its size quickly, but it stays with the bowler.
MIN_TOTAL_GROWTH = 0.5

# Share of short steps that continue in the direction of the step before. A bounce turns only one.
MIN_STEADY_SHARE = 0.7
STEP_SECONDS = 0.035

MIN_DETECTED_SHARE = 0.5

# Typical distance, as a fraction of the frame height, between a point and the curve through its
# neighbors. Random flicker is far above it, and a ball with large pixel errors is still below.
MAX_ROUGHNESS = 0.003
ROUGHNESS_POINTS = 5


@dataclass(frozen=True)
class BallTrack:
    """Detections that follow one moving object."""

    frames: tuple[int, ...]
    points: Array
    sizes: Array
    confidence: float

    def is_ball(self, fps: float) -> bool:
        """Check that the object flies down the pitch: for long enough, steadily and away."""
        seconds = (self.frames[-1] - self.frames[0]) / fps
        travel = float(np.linalg.norm(np.ptp(self.points, axis=0)))
        return (
            len(self.frames) >= MIN_DETECTIONS
            and seconds >= MIN_TRACK_SECONDS
            and travel >= MIN_TRAVEL
            and len(self.frames) >= MIN_DETECTED_SHARE * seconds * fps
            and self._measure_distance_growth(fps)
            >= max(MIN_DISTANCE_GROWTH, MIN_TOTAL_GROWTH / seconds)
            and self._measure_steadiness(fps) >= MIN_STEADY_SHARE
            and self._measure_roughness() <= MAX_ROUGHNESS
        )

    def _measure_distance_growth(self, fps: float) -> float:
        """Distance from the camera is proportional to one divided by the size in the image."""
        seconds = (np.array(self.frames) - self.frames[0]) / fps
        growth, first = np.polyfit(seconds, 1 / np.maximum(self.sizes, 1e-6), 1)
        return float(growth / first) if first > 0 else 0.0

    def _measure_steadiness(self, fps: float) -> float:
        stride = max(1, round(STEP_SECONDS * fps))
        steps = np.diff(self.points[::stride], axis=0)
        if len(steps) < 2:
            return 1.0
        return float(np.mean(np.sum(steps[1:] * steps[:-1], axis=1) > 0))

    def _measure_roughness(self) -> float:
        frames = np.array(self.frames, dtype=np.float64)
        errors = []
        for index in range(len(frames)):
            start = min(max(index - ROUGHNESS_POINTS // 2, 0), len(frames) - ROUGHNESS_POINTS)
            near = slice(start, start + ROUGHNESS_POINTS)
            curve = np.polyfit(frames[near] - frames[index], self.points[near], 2)
            errors.append(float(np.linalg.norm(self.points[index] - curve[2])))
        return float(np.median(errors))
