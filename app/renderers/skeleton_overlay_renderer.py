from itertools import product

import cv2

from app.schemas.arm_action import ElbowAngle
from app.schemas.pose_frame import BowlingArm, Keypoint, KeypointName, PoseFrame
from app.schemas.video import Image, Video, VideoFrame

Color = tuple[int, int, int]

# Colors are BGR.
BODY_COLOR: Color = (230, 200, 60)
ARM_COLOR: Color = (0, 140, 255)
TEXT_COLOR: Color = (255, 255, 255)
OUTLINE_COLOR: Color = (0, 0, 0)

REFERENCE_HEIGHT = 720
RELEASE_LABEL = "RELEASE (estimated)"

BONES: tuple[tuple[KeypointName, KeypointName], ...] = (
    (KeypointName.LEFT_SHOULDER, KeypointName.RIGHT_SHOULDER),
    (KeypointName.LEFT_SHOULDER, KeypointName.LEFT_ELBOW),
    (KeypointName.LEFT_ELBOW, KeypointName.LEFT_WRIST),
    (KeypointName.RIGHT_SHOULDER, KeypointName.RIGHT_ELBOW),
    (KeypointName.RIGHT_ELBOW, KeypointName.RIGHT_WRIST),
    (KeypointName.LEFT_SHOULDER, KeypointName.LEFT_HIP),
    (KeypointName.RIGHT_SHOULDER, KeypointName.RIGHT_HIP),
    (KeypointName.LEFT_HIP, KeypointName.RIGHT_HIP),
    (KeypointName.LEFT_HIP, KeypointName.LEFT_KNEE),
    (KeypointName.LEFT_KNEE, KeypointName.LEFT_ANKLE),
    (KeypointName.RIGHT_HIP, KeypointName.RIGHT_KNEE),
    (KeypointName.RIGHT_KNEE, KeypointName.RIGHT_ANKLE),
)


class SkeletonOverlayRenderer:
    """Draws the skeleton, the bowling-arm elbow angle and the release label on a video."""

    def __init__(self, min_keypoint_confidence: float) -> None:
        self._min_keypoint_confidence = min_keypoint_confidence

    def render(
        self,
        video: Video,
        poses: list[PoseFrame],
        arm: BowlingArm,
        elbow_angles: list[ElbowAngle],
        release_frame_index: int | None,
    ) -> Video:
        """Return a copy of the video with overlays. The input frames are not changed."""
        pose_by_frame = {pose.frame_index: pose for pose in poses}
        angle_by_frame = {angle.frame_index: angle.angle_degrees for angle in elbow_angles}
        scale = video.metadata.height / REFERENCE_HEIGHT
        frames: list[VideoFrame] = []
        for frame in video.frames:
            image = frame.image.copy()
            pose = pose_by_frame.get(frame.index)
            if pose is not None:
                self._draw_skeleton(image, pose, arm, scale)
                self._draw_elbow_angle(image, pose, arm, angle_by_frame.get(frame.index), scale)
            if frame.index == release_frame_index:
                position = (round(20 * scale), round(50 * scale))
                self._draw_text(image, RELEASE_LABEL, position, scale)
            frames.append(VideoFrame(index=frame.index, image=image))
        return Video(metadata=video.metadata, frames=frames)

    def _draw_skeleton(self, image: Image, pose: PoseFrame, arm: BowlingArm, scale: float) -> None:
        arm_points = {arm.shoulder, arm.elbow, arm.wrist}
        thickness = max(1, round(4 * scale))
        for start_name, end_name in BONES:
            start = pose.get_confident(start_name, self._min_keypoint_confidence)
            end = pose.get_confident(end_name, self._min_keypoint_confidence)
            if start is None or end is None:
                continue
            color = ARM_COLOR if {start_name, end_name} <= arm_points else BODY_COLOR
            cv2.line(
                image, self._to_pixel(start), self._to_pixel(end), color, thickness, cv2.LINE_AA
            )
            for point in (start, end):
                cv2.circle(image, self._to_pixel(point), thickness, color, cv2.FILLED, cv2.LINE_AA)

    def _draw_elbow_angle(
        self,
        image: Image,
        pose: PoseFrame,
        arm: BowlingArm,
        angle_degrees: float | None,
        scale: float,
    ) -> None:
        elbow = pose.get_confident(arm.elbow, self._min_keypoint_confidence)
        if elbow is None or angle_degrees is None:
            return
        x, y = self._to_pixel(elbow)
        self._draw_text(image, f"{angle_degrees:.0f} deg", (x + round(14 * scale), y), scale)

    @staticmethod
    def _draw_text(image: Image, text: str, position: tuple[int, int], scale: float) -> None:
        x, y = position
        thickness = max(1, round(2 * scale))
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Thicker text is also wider, so the outline is the same text shifted in each direction.
        for shift_x, shift_y in product((-thickness, 0, thickness), repeat=2):
            shifted = (x + shift_x, y + shift_y)
            cv2.putText(image, text, shifted, font, scale, OUTLINE_COLOR, thickness, cv2.LINE_AA)
        cv2.putText(image, text, position, font, scale, TEXT_COLOR, thickness, cv2.LINE_AA)

    @staticmethod
    def _to_pixel(point: Keypoint) -> tuple[int, int]:
        return round(point.x), round(point.y)
