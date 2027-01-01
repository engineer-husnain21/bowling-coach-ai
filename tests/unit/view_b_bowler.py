"""A fake bowler seen from view B: running away from the camera and bowling over the shoulder."""

import math

from app.schemas.pose_frame import BowlingArm, Keypoint, PoseFrame
from tests.unit.view_b_camera import project

SHOULDER_HEIGHT = 1.5
ARM_LENGTH = 0.6
RUN_SPEED = 5.0
ARM_SPEED_DEGREES = 1000.0
RELEASE_Y = 0.0


def make_arm_poses(fps: float, release_frame: int, frame_count: int) -> list[PoseFrame]:
    """Return poses whose right arm points straight up at `release_frame`."""
    arm = BowlingArm.RIGHT
    poses = []
    for index in range(frame_count):
        seconds = (index - release_frame) / fps
        # The arm hangs down, swings over in one turn, and hangs down again.
        angle = math.radians(min(max(ARM_SPEED_DEGREES * seconds, -180.0), 180.0))
        shoulder_y = RELEASE_Y + RUN_SPEED * seconds
        keypoints = {}
        for name, distance in ((arm.shoulder, 0.0), (arm.elbow, 0.5), (arm.wrist, 1.0)):
            reach = distance * ARM_LENGTH
            pixel = project(
                -0.5,
                shoulder_y + reach * math.sin(angle),
                SHOULDER_HEIGHT + reach * math.cos(angle),
            )
            keypoints[name] = Keypoint(x=pixel.x, y=pixel.y, confidence=1)
        poses.append(PoseFrame(frame_index=index, keypoints=keypoints))
    return poses
