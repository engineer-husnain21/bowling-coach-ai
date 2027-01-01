from itertools import product

import cv2

from app.schemas.video import Image

Color = tuple[int, int, int]

# Colors are BGR.
TEXT_COLOR: Color = (255, 255, 255)
OUTLINE_COLOR: Color = (0, 0, 0)


def draw_outlined_text(image: Image, text: str, position: tuple[int, int], scale: float) -> None:
    """Draw white text with a black outline, readable on any background."""
    x, y = position
    thickness = max(1, round(2 * scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Thicker text is also wider, so the outline is the same text shifted in each direction.
    for shift_x, shift_y in product((-thickness, 0, thickness), repeat=2):
        shifted = (x + shift_x, y + shift_y)
        cv2.putText(image, text, shifted, font, scale, OUTLINE_COLOR, thickness, cv2.LINE_AA)
    cv2.putText(image, text, position, font, scale, TEXT_COLOR, thickness, cv2.LINE_AA)
