"""A fake bowler seen from view A: side-on, running from left to right."""

import math
from itertools import pairwise

from app.schemas.pose_frame import BowlingArm, Keypoint, KeypointName, PoseFrame

GROUND_Y = 600.0
HIP_Y = 400.0
STRIDE = 160.0
RUN_SPEED = 900.0
FOOT_LIFT = 50.0
SWING_SECONDS = 0.25

# Steady 4 steps per second, then the longer back foot and front foot landings.
STEP_TIMES = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.85, 2.05]
LANDING_TIME = STEP_TIMES[-1]
RELEASE_TIME = 2.15


def make_run_up(
    fps: float,
    step_times: list[float] | None = None,
    arm: BowlingArm = BowlingArm.RIGHT,
    direction: int = 1,
    camera_speed: float = 0.0,
) -> list[PoseFrame]:
    """Return poses up to release. The feet are widest apart at each step time.

    The front foot lands at the last step time and then stays on the ground.
    """
    times = step_times or STEP_TIMES
    front = "left" if arm is BowlingArm.RIGHT else "right"
    poses = []
    for index in range(round(RELEASE_TIME * fps) + 1):
        time = index / fps
        hip_x = (RUN_SPEED - camera_speed) * min(time, times[-1])
        half = _get_front_lead(time, times) / 2
        points = {
            f"{front}_ankle": (hip_x + half, GROUND_Y - _get_lift(time, times[-1])),
            f"{arm.value}_ankle": (hip_x - half, GROUND_Y),
        }
        for side, x in ((front, hip_x + half), (arm.value, hip_x - half)):
            points[f"{side}_hip"] = (hip_x, HIP_Y)
            points[f"{side}_knee"] = ((hip_x + x) / 2, (HIP_Y + GROUND_Y) / 2)
        keypoints = {
            KeypointName(name): Keypoint(x=1000 + direction * (x - 1000), y=y, confidence=1)
            for name, (x, y) in points.items()
        }
        poses.append(PoseFrame(frame_index=index, keypoints=keypoints))
    return poses


def _get_front_lead(time: float, times: list[float]) -> float:
    """Return how far the front foot is ahead. It leads at the last step and every second before."""
    signs = [(-1) ** (len(times) - 1 - index) for index in range(len(times))]
    if time <= times[0]:
        return STRIDE * signs[0] * math.sin(math.pi / 2 * time / times[0])
    for (start, end), sign in zip(pairwise(times), signs, strict=False):
        if time <= end:
            return STRIDE * sign * math.cos(math.pi * (time - start) / (end - start))
    return STRIDE


def _get_lift(time: float, landing: float) -> float:
    """Return the front foot's height while it swings forward to land."""
    progress = (time - landing + SWING_SECONDS) / SWING_SECONDS
    return FOOT_LIFT * math.sin(math.pi * progress) if 0 < progress < 1 else 0.0
