"""Builders for small fake inputs shared by unit tests."""

import math

import numpy as np

from app.schemas.pose_frame import BowlingArm, Keypoint, PoseFrame
from app.schemas.video import Video, VideoFrame, VideoMetadata

SHOULDER = (200.0, 200.0)
SEGMENT_LENGTH = 50.0


def make_video(frame_count: int = 3, width: int = 64, height: int = 48, fps: float = 30.0) -> Video:
    """Return a 30 fps file, captured at `fps`, whose frames are each one solid gray level."""
    frames = [
        VideoFrame(index=index, image=np.full((height, width, 3), index * 10 % 256, dtype=np.uint8))
        for index in range(frame_count)
    ]
    metadata = VideoMetadata(
        fps=fps, file_fps=30.0, width=width, height=height, frame_count=frame_count
    )
    return Video(metadata=metadata, frames=frames)


def make_arm_pose(
    frame_index: int,
    raise_degrees: float,
    elbow_degrees: float = 180.0,
    arm: BowlingArm = BowlingArm.RIGHT,
    confidence: float = 1.0,
) -> PoseFrame:
    """Return a pose with one arm.

    `raise_degrees` is the upper arm direction: -90 hangs down, 0 is horizontal, 90 points up.
    `elbow_degrees` is the inner elbow angle: 180 is straight.
    """
    upper = math.radians(raise_degrees)
    lower = upper + math.radians(180.0 - elbow_degrees)
    elbow = _move(SHOULDER, upper)
    points = {arm.shoulder: SHOULDER, arm.elbow: elbow, arm.wrist: _move(elbow, lower)}
    return PoseFrame(
        frame_index=frame_index,
        keypoints={
            name: Keypoint(x=x, y=y, confidence=confidence) for name, (x, y) in points.items()
        },
    )


def add_noise(poses: list[PoseFrame], seed: int = 0, pixels: float = 2.0) -> list[PoseFrame]:
    """Move every keypoint by random pixel errors, like a real pose model does."""
    rng = np.random.default_rng(seed)
    return [
        PoseFrame(
            frame_index=pose.frame_index,
            keypoints={
                name: Keypoint(
                    x=point.x + rng.normal(0, pixels),
                    y=point.y + rng.normal(0, pixels),
                    confidence=point.confidence,
                )
                for name, point in pose.keypoints.items()
            },
        )
        for pose in poses
    ]


def _move(start: tuple[float, float], angle: float) -> tuple[float, float]:
    return (
        start[0] + SEGMENT_LENGTH * math.cos(angle),
        start[1] - SEGMENT_LENGTH * math.sin(angle),
    )
