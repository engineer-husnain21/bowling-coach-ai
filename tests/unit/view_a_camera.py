"""A simulated view A camera: side-on, level with the bowling crease, looking across the pitch."""

import math

from app.schemas.marked_image import ImagePoint
from app.schemas.no_ball import PoppingCrease
from app.schemas.pose_frame import BowlingArm, Keypoint, KeypointName, PoseFrame

WIDTH, HEIGHT = 1920, 1080
FOCAL_LENGTH = 1500.0
CAMERA_DISTANCE = 10.0
CAMERA_HEIGHT = 1.5
POPPING_CREASE = 1.22

LEG_LENGTH_RATIO = 0.491
ANKLE_HEIGHT_RATIO = 0.039


def project(along: float, height: float, nearer: float = 0.0, direction: int = 1) -> ImagePoint:
    """Return the pixel of a point in meters.

    `along` runs from the bowling crease toward the batter, `nearer` from the middle of the pitch
    toward the camera. `direction` is 1 when the bowler runs left to right.
    """
    depth = CAMERA_DISTANCE - nearer
    return ImagePoint(
        x=WIDTH / 2 + direction * FOCAL_LENGTH * along / depth,
        y=HEIGHT / 2 + FOCAL_LENGTH * (CAMERA_HEIGHT - height) / depth,
    )


def make_crease(direction: int = 1) -> PoppingCrease:
    return PoppingCrease(
        first=project(POPPING_CREASE, 0, nearer=1.5, direction=direction),
        second=project(POPPING_CREASE, 0, nearer=-1.5, direction=direction),
        image_width=WIDTH,
        image_height=HEIGHT,
    )


def make_landing_pose(
    past_crease_cm: float,
    frame_index: int = 0,
    arm: BowlingArm = BowlingArm.RIGHT,
    nearer: float = 0.0,
    direction: int = 1,
    bowler_height: float = 1.8,
) -> PoseFrame:
    """Return the legs at front foot landing, with the ankle the given distance past the crease."""
    ankle = POPPING_CREASE + past_crease_cm / 100
    ankle_height = ANKLE_HEIGHT_RATIO * bowler_height
    leg = LEG_LENGTH_RATIO * bowler_height
    hip_back = 0.35
    hip_height = ankle_height + math.sqrt(leg**2 - hip_back**2)
    points: dict[KeypointName, tuple[float, float]] = {
        arm.front_ankle: (ankle, ankle_height),
        arm.front_knee: (ankle - hip_back / 2, (ankle_height + hip_height) / 2),
        arm.front_hip: (ankle - hip_back, hip_height),
        arm.back_ankle: (ankle - 1.5, ankle_height + 0.1),
    }
    keypoints = {}
    for name, (along, height) in points.items():
        pixel = project(along, height, nearer, direction)
        keypoints[name] = Keypoint(x=pixel.x, y=pixel.y, confidence=1)
    return PoseFrame(frame_index=frame_index, keypoints=keypoints)
