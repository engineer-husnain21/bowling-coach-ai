"""A simulated delivery filmed by the view B camera: gravity, one bounce, then on to the batter."""

from typing import NamedTuple

import numpy as np

from app.schemas.ball import BallDetection, BallFrame
from tests.unit.view_b_camera import DISTANCE_BEHIND_STUMPS, FOCAL_LENGTH, project

GRAVITY = 9.81
BALL_RADIUS = 0.036
RELEASE_HEIGHT = 2.1
RELEASE_FRAME = 20
END_Y = 19.5


class Delivery(NamedTuple):
    """A ball released `release_y` meters past the bowler's stumps at a constant forward speed."""

    speed_kmh: float = 110.0
    bounce_x: float = -0.3
    bounce_y: float = 13.5
    release_x: float = -0.5
    release_y: float = 0.0

    @property
    def flight_seconds(self) -> float:
        return (self.bounce_y - self.release_y) / (self.speed_kmh / 3.6)

    def locate(self, seconds: float) -> tuple[float, float, float]:
        """Return x, y and height in meters."""
        speed, flight = self.speed_kmh / 3.6, self.flight_seconds
        drop = RELEASE_HEIGHT - BALL_RADIUS
        rise = (GRAVITY * flight**2 / 2 - drop) / flight
        sideways = (self.bounce_x - self.release_x) / flight
        if seconds <= flight:
            height = RELEASE_HEIGHT + rise * seconds - GRAVITY * seconds**2 / 2
            return self.release_x + sideways * seconds, self.release_y + speed * seconds, height
        after = seconds - flight
        bounce_rise = 0.6 * (GRAVITY * flight - rise)
        height = BALL_RADIUS + bounce_rise * after - GRAVITY * after**2 / 2
        return self.bounce_x + sideways * after, self.bounce_y + 0.85 * speed * after, height


def make_ball_frames(
    delivery: Delivery,
    fps: float,
    noise: float = 0.0,
    miss_rate: float = 0.0,
    false_points: tuple[tuple[float, float], ...] = (),
    seed: int = 0,
) -> list[BallFrame]:
    """Return detections from release until the ball reaches the batter.

    `false_points` are seen in every frame, more confidently than the ball.
    """
    rng = np.random.default_rng(seed)
    frames: list[BallFrame] = []
    while True:
        x, y, height = delivery.locate(len(frames) / fps)
        if y > END_Y:
            return frames
        pixel = project(x, y, height)
        size = 2 * BALL_RADIUS * FOCAL_LENGTH / (y + DISTANCE_BEHIND_STUMPS)
        detections = [
            BallDetection(
                x=false_x + rng.normal(0, 1), y=false_y + rng.normal(0, 1), size=10, confidence=0.9
            )
            for false_x, false_y in false_points
        ]
        if rng.random() >= miss_rate:
            detections.append(
                BallDetection(
                    x=pixel.x + rng.normal(0, noise),
                    y=pixel.y + rng.normal(0, noise),
                    size=size * rng.uniform(0.85, 1.15),
                    confidence=0.5,
                )
            )
        frames.append(BallFrame(frame_index=RELEASE_FRAME + len(frames), detections=detections))
