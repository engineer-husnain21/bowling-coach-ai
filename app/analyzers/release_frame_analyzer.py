import math
from itertools import groupby
from typing import NamedTuple

from app.analyzers.base_analyzer import BaseAnalyzer
from app.schemas.pose_frame import BowlingArm, PoseFrame
from app.schemas.release_frame import ReleaseFrameInput, ReleaseFrameOutput


class _WristSample(NamedTuple):
    """Wrist relative to the shoulder. Negative y is above it. Speed is in pixels per frame."""

    frame_index: int
    x: float
    y: float
    speed: float


class ReleaseFrameAnalyzer(BaseAnalyzer[ReleaseFrameInput, ReleaseFrameOutput]):
    """Estimates the release frame from the bowling arm alone.

    The arm can be raised more than once in a clip (gather, delivery, appeal). The delivery is
    the raise with the fastest wrist, and release is taken as the highest wrist point in it.
    """

    def __init__(self, min_keypoint_confidence: float) -> None:
        self._min_keypoint_confidence = min_keypoint_confidence

    def analyze(self, data: ReleaseFrameInput) -> ReleaseFrameOutput:
        raises = self._split_into_raises(self._get_samples(data.poses, data.arm))
        if not raises:
            return ReleaseFrameOutput(frame_index=None)
        delivery = max(raises, key=lambda samples: max(sample.speed for sample in samples))
        release = min(delivery, key=lambda sample: sample.y)
        return ReleaseFrameOutput(frame_index=release.frame_index)

    @staticmethod
    def _split_into_raises(samples: list[_WristSample]) -> list[list[_WristSample]]:
        """Group consecutive samples that have the wrist above the shoulder."""
        return [
            list(group)
            for is_raised, group in groupby(samples, key=lambda sample: sample.y < 0)
            if is_raised
        ]

    def _get_samples(self, poses: list[PoseFrame], arm: BowlingArm) -> list[_WristSample]:
        samples: list[_WristSample] = []
        for pose in poses:
            shoulder = pose.get_confident(arm.shoulder, self._min_keypoint_confidence)
            wrist = pose.get_confident(arm.wrist, self._min_keypoint_confidence)
            if shoulder is None or wrist is None:
                continue
            x, y = wrist.x - shoulder.x, wrist.y - shoulder.y
            speed = 0.0
            if samples:
                last = samples[-1]
                speed = math.hypot(x - last.x, y - last.y) / (pose.frame_index - last.frame_index)
            samples.append(_WristSample(pose.frame_index, x, y, speed))
        return samples
