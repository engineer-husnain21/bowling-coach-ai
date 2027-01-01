import cv2
import numpy as np

from app.renderers.text import OUTLINE_COLOR, Color, draw_outlined_text
from app.schemas.ball import BallTrajectoryOutput
from app.schemas.ball_speed import BallSpeedOutput
from app.schemas.video import Image, Video, VideoFrame

# Colors are BGR.
PATH_COLOR: Color = (60, 60, 255)
BOUNCE_COLOR: Color = (0, 220, 255)

REFERENCE_HEIGHT = 720
RELEASE_LABEL = "RELEASE (estimated)"


class BallTrajectoryOverlayRenderer:
    """Draws the ball path, the bounce and the average speed (release to bounce) on a video."""

    def render(
        self,
        video: Video,
        trajectory: BallTrajectoryOutput,
        speed: BallSpeedOutput,
        release_frame_index: int | None,
    ) -> Video:
        """Return a copy of the video with overlays. The input frames are not changed.

        The path grows with the ball. The bounce and the speed appear from the bounce onward.
        """
        scale = video.metadata.height / REFERENCE_HEIGHT
        frames: list[VideoFrame] = []
        for frame in video.frames:
            image = frame.image.copy()
            self._draw_path(image, trajectory, frame.index, scale)
            bounce = trajectory.bounce
            if bounce is not None and frame.index >= bounce.frame_index:
                center = (round(bounce.position.x), round(bounce.position.y))
                radius = max(3, round(9 * scale))
                cv2.circle(image, center, radius, OUTLINE_COLOR, max(2, round(4 * scale)))
                cv2.circle(image, center, radius, BOUNCE_COLOR, max(1, round(2 * scale)))
                self._draw_speed(image, speed, scale)
            if frame.index == release_frame_index:
                draw_outlined_text(
                    image, RELEASE_LABEL, (round(20 * scale), round(50 * scale)), scale
                )
            frames.append(VideoFrame(index=frame.index, image=image))
        return Video(metadata=video.metadata, frames=frames)

    @staticmethod
    def _draw_path(
        image: Image, trajectory: BallTrajectoryOutput, frame_index: int, scale: float
    ) -> None:
        points = [
            (round(position.x), round(position.y))
            for position in trajectory.positions
            if position.frame_index <= frame_index
        ]
        if len(points) > 1:
            thickness = max(1, round(3 * scale))
            cv2.polylines(image, [np.array(points)], False, PATH_COLOR, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_speed(image: Image, speed: BallSpeedOutput, scale: float) -> None:
        """Write the speed with its label. An implausible speed is not shown."""
        if speed.average_speed_kmh is None or not speed.is_plausible:
            return
        text = f"{speed.average_speed_kmh:.0f} km/h {speed.label}"
        draw_outlined_text(image, text, (round(20 * scale), round(90 * scale)), 0.8 * scale)
