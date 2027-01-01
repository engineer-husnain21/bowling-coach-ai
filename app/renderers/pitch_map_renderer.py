import cv2
import numpy as np

from app.renderers.text import Color
from app.schemas.pitch_calibration import (
    HALF_STUMPS_WIDTH_METERS,
    PITCH_LENGTH_METERS,
    PITCH_WIDTH_METERS,
)
from app.schemas.pitch_map import LENGTH_STARTS, BallLength, BatterHand, PitchMapOutput
from app.schemas.video import Image

PIXELS_PER_METER = 40
TOP_MARGIN = 120
BOTTOM_MARGIN = 50
SIDE_MARGIN = 190

POPPING_CREASE_METERS = 1.22

# Colors are BGR.
BACKGROUND_COLOR: Color = (60, 105, 60)
CREASE_COLOR: Color = (255, 255, 255)
STUMPS_COLOR: Color = (30, 50, 90)
BALL_COLOR: Color = (40, 40, 220)
TEXT_COLOR: Color = (255, 255, 255)
ZONE_COLORS: dict[BallLength, Color] = {
    BallLength.YORKER: (150, 185, 205),
    BallLength.FULL: (165, 200, 218),
    BallLength.GOOD: (130, 205, 160),
    BallLength.BACK_OF_A_LENGTH: (165, 200, 218),
    BallLength.SHORT: (150, 185, 205),
}


class PitchMapRenderer:
    """Draws the pitch from above with the bounce point. The bowler is at the bottom."""

    def render(self, pitch_map: PitchMapOutput) -> Image:
        width = 2 * SIDE_MARGIN + round(PITCH_WIDTH_METERS * PIXELS_PER_METER)
        height = TOP_MARGIN + BOTTOM_MARGIN + round(PITCH_LENGTH_METERS * PIXELS_PER_METER)
        image = np.full((height, width, 3), BACKGROUND_COLOR, dtype=np.uint8)
        self._draw_zones(image)
        self._draw_creases_and_stumps(image)
        self._draw_sides(image, pitch_map.batter_hand)
        if pitch_map.bounce is not None:
            center = self._to_pixel(pitch_map.bounce.x, pitch_map.bounce.y)
            cv2.circle(image, center, 9, CREASE_COLOR, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(image, center, 7, BALL_COLOR, cv2.FILLED, cv2.LINE_AA)
        self._draw_title(image, pitch_map)
        return image

    def _draw_zones(self, image: Image) -> None:
        end = PITCH_LENGTH_METERS
        for start, length in LENGTH_STARTS:
            near = max(start, 0.0)
            left, bottom = self._to_pixel(-PITCH_WIDTH_METERS / 2, PITCH_LENGTH_METERS - end)
            right, top = self._to_pixel(PITCH_WIDTH_METERS / 2, PITCH_LENGTH_METERS - near)
            cv2.rectangle(image, (left, top), (right, bottom), ZONE_COLORS[length], cv2.FILLED)
            label_y = self._to_pixel(0, PITCH_LENGTH_METERS - min((near + end) / 2, near + 2))[1]
            self._write(image, format_name(length), (right + 12, label_y + 5), 0.5)
            end = near

    def _draw_creases_and_stumps(self, image: Image) -> None:
        half_width = PITCH_WIDTH_METERS / 2
        creases = (
            0.0,
            POPPING_CREASE_METERS,
            PITCH_LENGTH_METERS - POPPING_CREASE_METERS,
            PITCH_LENGTH_METERS,
        )
        for y in creases:
            start, end = self._to_pixel(-half_width, y), self._to_pixel(half_width, y)
            cv2.line(image, start, end, CREASE_COLOR, 2)
        for y in (0.0, PITCH_LENGTH_METERS):
            for x in (-HALF_STUMPS_WIDTH_METERS, 0.0, HALF_STUMPS_WIDTH_METERS):
                cv2.circle(image, self._to_pixel(x, y), 2, STUMPS_COLOR, cv2.FILLED, cv2.LINE_AA)

    def _draw_sides(self, image: Image, batter_hand: BatterHand) -> None:
        """Name the off and leg side. A right-hander's off side is on the bowler's left."""
        y = TOP_MARGIN - 14
        left_name, right_name = (
            ("off", "leg") if batter_hand is BatterHand.RIGHT else ("leg", "off")
        )
        self._write(image, left_name, (SIDE_MARGIN - 40, y), 0.5)
        self._write(image, right_name, (image.shape[1] - SIDE_MARGIN + 12, y), 0.5)
        self._write(image, "bowler", (SIDE_MARGIN + 34, image.shape[0] - 18), 0.5)

    def _draw_title(self, image: Image, pitch_map: PitchMapOutput) -> None:
        if (
            pitch_map.length is None
            or pitch_map.line is None
            or pitch_map.meters_from_batter_stumps is None
        ):
            self._write(image, "No bounce found on the pitch", (16, 34), 0.65)
            return
        title = f"{format_name(pitch_map.length)}, {format_name(pitch_map.line).lower()}"
        self._write(image, title, (16, 34), 0.65)
        distance = f"{pitch_map.meters_from_batter_stumps:.1f} m from the batter's stumps"
        self._write(image, distance, (16, 62), 0.5)

    @staticmethod
    def _write(image: Image, text: str, position: tuple[int, int], scale: float) -> None:
        cv2.putText(
            image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT_COLOR, 1, cv2.LINE_AA
        )

    @staticmethod
    def _to_pixel(x: float, y: float) -> tuple[int, int]:
        """Convert pitch meters to a pixel in the map."""
        return (
            SIDE_MARGIN + round((x + PITCH_WIDTH_METERS / 2) * PIXELS_PER_METER),
            TOP_MARGIN + round((PITCH_LENGTH_METERS - y) * PIXELS_PER_METER),
        )


def format_name(name: str) -> str:
    """Turn a value such as `back_of_a_length` into readable text."""
    return name.replace("_", " ").capitalize()
