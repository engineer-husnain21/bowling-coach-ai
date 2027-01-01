from itertools import groupby, pairwise
from typing import NamedTuple

import numpy as np

from app.analyzers.base_analyzer import BaseAnalyzer
from app.schemas.marked_image import ImagePoint
from app.schemas.pose_frame import BowlingArm, KeypointName, PoseFrame
from app.schemas.run_up import FrontFootLanding, RunUpInput, RunUpOutput

# Lengths are fractions of the bowler's leg length in the image, so they fit any video size.
MIN_STEP_LENGTH = 0.3
GROUND_TOLERANCE = 0.05

MAX_TRACKING_GAP_SECONDS = 0.2
LANDING_SEARCH_SECONDS = 0.5

# The back foot and front foot landings that end the run-up.
DELIVERY_STRIDE_STEPS = 2


class _Stride(NamedTuple):
    """How far the left ankle is right of the right ankle, in pixels."""

    frame_index: int
    separation: float


class RunUpAnalyzer(BaseAnalyzer[RunUpInput, RunUpOutput]):
    """Measures run-up rhythm and finds the front foot landing in view A.

    The feet pass each other once per step, so each widest point between two passes is one step.
    This compares the feet with each other, so it also works when the camera follows the bowler.
    """

    def __init__(self, min_keypoint_confidence: float) -> None:
        self._min_keypoint_confidence = min_keypoint_confidence

    def analyze(self, data: RunUpInput) -> RunUpOutput:
        release = data.release_frame_index
        if release is None:
            return RunUpOutput()
        poses = [pose for pose in data.poses if pose.frame_index <= release]
        leg_lengths = [
            length
            for pose in poses
            if (length := pose.measure_front_leg(data.arm, self._min_keypoint_confidence))
        ]
        if not leg_lengths:
            return RunUpOutput()
        leg_length = float(np.median(leg_lengths))

        steps = self._find_steps(poses, leg_length, data.fps)[:-DELIVERY_STRIDE_STEPS]
        step_seconds = [(after - before) / data.fps for before, after in pairwise(steps)]
        return RunUpOutput(
            step_frame_indices=steps,
            steps_per_second=1 / float(np.mean(step_seconds)) if step_seconds else None,
            step_time_variation_percent=(
                100 * float(np.std(step_seconds) / np.mean(step_seconds))
                if len(step_seconds) > 1
                else None
            ),
            front_foot_landing=self._find_landing(poses, data.arm, release, leg_length, data.fps),
        )

    def _find_steps(self, poses: list[PoseFrame], leg_length: float, fps: float) -> list[int]:
        """Return the frame of the widest stance in each step, in order."""
        strides = self._get_strides(poses, MAX_TRACKING_GAP_SECONDS * fps)
        widest = [
            max(group, key=lambda stride: abs(stride.separation))
            for _, group in groupby(strides, key=lambda stride: stride.separation > 0)
        ]
        steps: list[_Stride] = []
        for stride in widest:
            if abs(stride.separation) < MIN_STEP_LENGTH * leg_length:
                continue
            if steps and (steps[-1].separation > 0) == (stride.separation > 0):
                # The feet only seemed to pass each other, so this is still the same step.
                steps[-1] = max(steps[-1], stride, key=lambda item: abs(item.separation))
            else:
                steps.append(stride)
        # A step already under way in the first frame has an unknown widest point.
        if steps and steps[0] == strides[0]:
            steps = steps[1:]
        return [step.frame_index for step in steps]

    def _get_strides(self, poses: list[PoseFrame], max_gap: float) -> list[_Stride]:
        """Return the foot separations after the last long tracking gap."""
        strides: list[_Stride] = []
        for pose in poses:
            left = pose.get_confident(KeypointName.LEFT_ANKLE, self._min_keypoint_confidence)
            right = pose.get_confident(KeypointName.RIGHT_ANKLE, self._min_keypoint_confidence)
            if left is None or right is None:
                continue
            if strides and pose.frame_index - strides[-1].frame_index > max_gap:
                strides = []
            strides.append(_Stride(pose.frame_index, left.x - right.x))
        return strides

    def _find_landing(
        self, poses: list[PoseFrame], arm: BowlingArm, release: int, leg_length: float, fps: float
    ) -> FrontFootLanding | None:
        """Walk back from release to the first frame in which the front foot was on the ground.

        Returns None when the foot is not on the ground at release or its landing is not visible.
        """
        first_frame = release - LANDING_SEARCH_SECONDS * fps
        ankles = [
            (pose.frame_index, ankle)
            for pose in poses
            if pose.frame_index >= first_frame
            and (ankle := pose.get_confident(arm.front_ankle, self._min_keypoint_confidence))
        ]
        if not ankles:
            return None
        ground = max(ankle.y for _, ankle in ankles)
        landing = None
        for frame_index, ankle in reversed(ankles):
            if ground - ankle.y > GROUND_TOLERANCE * leg_length:
                break
            landing = (frame_index, ankle)
        if landing is None or landing[0] == ankles[0][0]:
            return None
        frame_index, ankle = landing
        return FrontFootLanding(
            frame_index=frame_index,
            seconds_before_release=(release - frame_index) / fps,
            ankle=ImagePoint(x=ankle.x, y=ankle.y),
        )
