"""Rendered view B frames: a white ball, shaking trees and a bowler who runs down the pitch."""

import math

import cv2
import numpy as np
from numpy.typing import NDArray

from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_calibration import PitchCorners
from app.schemas.video import Image, VideoFrame
from tests.unit.view_b_ball import BALL_RADIUS, END_Y, RELEASE_FRAME, Delivery
from tests.unit.view_b_camera import FOCAL_LENGTH, HEIGHT, WIDTH, make_corners, project

SCALE = 2 / 3
SCENE_WIDTH, SCENE_HEIGHT = round(WIDTH * SCALE), round(HEIGHT * SCALE)
EXPOSURE_SECONDS = 1 / 1000
SUB_PIXELS = 4

WHITE = (235, 240, 240)
RED = (40, 40, 170)


def make_scene_corners() -> PitchCorners:
    corners = make_corners()
    points = {
        name: ImagePoint(x=getattr(corners, name).x * SCALE, y=getattr(corners, name).y * SCALE)
        for name in ("bowler_left", "bowler_right", "batter_left", "batter_right")
    }
    return PitchCorners(**points, image_width=SCENE_WIDTH, image_height=SCENE_HEIGHT)


def locate_ball(delivery: Delivery, seconds: float) -> tuple[float, float]:
    """Return the true ball center in scene pixels."""
    pixel = project(*delivery.locate(seconds))
    return pixel.x * SCALE, pixel.y * SCALE


def make_scene(
    delivery: Delivery | None,
    fps: float,
    ball_color: tuple[int, int, int] = WHITE,
    has_trees: bool = True,
    has_bowler: bool = True,
    frame_count: int | None = None,
    seed: int = 0,
) -> list[VideoFrame]:
    """Return frames from release until the ball reaches the batter, and 0.3 s more."""
    rng = np.random.default_rng(seed)
    if frame_count is None:
        flight = delivery or Delivery()
        frame_count = round((END_Y / (flight.speed_kmh / 3.6) + 0.3) * fps)
    background = _make_ground(rng)
    leaves = _make_leaves(rng)
    noise = np.round(rng.normal(0, 2.5, background.shape)).astype(np.int16)
    frames = []
    for index in range(frame_count):
        seconds = index / fps
        image = background.copy()
        if has_trees:
            _draw_trees(image, leaves, seconds)
        if has_bowler:
            _draw_bowler(image, seconds)
        if delivery is not None and delivery.locate(seconds)[1] < END_Y:
            _draw_ball(image, delivery, seconds, ball_color)
        noisy = image + np.roll(noise, rng.integers(0, SCENE_HEIGHT), axis=0)
        frames.append(
            VideoFrame(index=RELEASE_FRAME + index, image=np.clip(noisy, 0, 255).astype(np.uint8))
        )
    return frames


def _make_ground(rng: np.random.Generator) -> Image:
    image = np.full((SCENE_HEIGHT, SCENE_WIDTH, 3), (70, 120, 75), dtype=np.uint8)
    image[: round(200 * SCALE)] = (205, 180, 145)
    pitch = [(-1.525, -1.0), (1.525, -1.0), (1.525, 21.3), (-1.525, 21.3)]
    outline = [(project(x, y).x * SCALE, project(x, y).y * SCALE) for x, y in pitch]
    cv2.fillPoly(image, [np.round(outline).astype(np.int32)], (130, 165, 185))
    texture = cv2.GaussianBlur(rng.normal(0, 40, image.shape[:2]), (0, 0), 2)
    return np.clip(image + texture[:, :, None], 0, 255).astype(np.uint8)


def _make_leaves(rng: np.random.Generator) -> Image:
    """Return foliage with bright gaps of sky, about as large as the ball."""
    blobs = cv2.GaussianBlur(rng.normal(0, 1, (SCENE_HEIGHT, SCENE_WIDTH)), (0, 0), 2)
    is_sky = (blobs > 1.5 * blobs.std())[:, :, None]
    return np.where(is_sky, (235, 230, 225), (45, 80, 50)).astype(np.uint8)


def _draw_trees(image: Image, leaves: Image, seconds: float) -> None:
    """Draw foliage up to just below the horizon. Each part sways by itself by a few pixels."""
    band = slice(round(150 * SCALE), round(310 * SCALE))
    rows, columns = np.indices(leaves[band].shape[:2], dtype=np.float32)
    sway = 2.0 * np.sin(12 * seconds + columns / 40) + np.sin(31 * seconds + rows / 15)
    moved = cv2.remap(
        leaves[band],
        columns + sway.astype(np.float32),
        rows,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    image[band] = moved


def _draw_bowler(image: Image, seconds: float) -> None:
    """Draw a dark body with two swinging pale hands, following through down the pitch."""
    y = 1.5 + 4 * min(seconds, 0.6)
    scale = FOCAL_LENGTH * SCALE / (y + 5)
    feet = project(0.35, y)
    x, ground = feet.x * SCALE, feet.y * SCALE
    size = (round(0.25 * scale), round(0.75 * scale))
    center = (round(x), round(ground - 0.85 * scale))
    cv2.ellipse(image, center, size, 0, 0, 360, (60, 45, 40), cv2.FILLED)
    for side in (-1, 1):
        angle = side * 1.2 + 6 * seconds
        hand = (x + 0.65 * scale * math.sin(angle), ground - (1.2 - 0.5 * math.cos(angle)) * scale)
        cv2.circle(image, _round(hand), round(0.05 * scale), (140, 170, 215), cv2.FILLED)


def _draw_ball(
    image: Image, delivery: Delivery, seconds: float, color: tuple[int, int, int]
) -> None:
    """Draw the ball with motion blur and soft edges, which matter at a few pixels."""
    x, y = locate_ball(delivery, seconds)
    radius = BALL_RADIUS * FOCAL_LENGTH * SCALE / (delivery.locate(seconds)[1] + 5)
    left, top = math.floor(x) - 20, math.floor(y) - 20
    area = image[top : top + 40, left : left + 40]
    cover: NDArray[np.float64] = np.zeros(area.shape[:2])
    for part in np.linspace(-0.5, 0.5, 5):
        part_x, part_y = locate_ball(delivery, max(0.0, seconds + part * EXPOSURE_SECONDS))
        disc = np.zeros((40 * SUB_PIXELS, 40 * SUB_PIXELS), dtype=np.uint8)
        center = ((part_x - left + 0.5) * SUB_PIXELS, (part_y - top + 0.5) * SUB_PIXELS)
        cv2.circle(disc, _round(center), round(radius * SUB_PIXELS), 255, cv2.FILLED)
        cover += cv2.resize(disc, (40, 40), interpolation=cv2.INTER_AREA) / 255 / 5
    area[:] = np.round(area * (1 - cover[:, :, None]) + np.array(color) * cover[:, :, None])


def _round(point: tuple[float, float]) -> tuple[int, int]:
    return round(point[0]), round(point[1])
