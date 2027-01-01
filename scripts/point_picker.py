"""A window for clicking points on a video frame, shared by the marking tools."""

from collections.abc import Callable, Sequence

import cv2
import numpy as np

from app.core.exceptions import InvalidInputError
from app.schemas.marked_image import ImagePoint
from app.schemas.video import Image

WINDOW = "Mark points"
MAX_DISPLAY_SIDE = 1280

ZOOM = 4
ZOOM_RADIUS = 20
TEXT_BAND_HEIGHT = 60

KEY_ENTER = 13
KEY_ESCAPE = 27
KEY_UNDO = ord("u")

LINE_COLOR = (0, 220, 255)
GUIDE_COLOR = (255, 0, 255)
TEXT_COLOR = (255, 255, 255)
ERROR_COLOR = (80, 80, 255)


class PointPicker:
    """Holds the clicked points and draws them on a copy of the frame that fits the screen.

    `check_points` receives the full set of points. It returns guide points to draw so the user
    can judge the result, or raises InvalidInputError when the points cannot be right.
    """

    def __init__(
        self,
        image: Image,
        labels: Sequence[str],
        check_points: Callable[[list[ImagePoint]], list[ImagePoint]],
        confirm_text: str,
    ) -> None:
        self._image = image
        self._labels = labels
        self._check_points = check_points
        self._confirm_text = confirm_text
        height, width = image.shape[:2]
        self._scale = min(1.0, MAX_DISPLAY_SIDE / max(height, width))
        size = (round(width * self._scale), round(height * self._scale))
        self._display = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        self._points: list[ImagePoint] = []
        self._cursor: tuple[int, int] | None = None

    def handle_mouse(self, event: int, x: int, y: int, _flags: int, _data: object) -> None:
        """Receive mouse events in display pixels. Points are kept in full-size pixels."""
        self._cursor = (x, y)
        is_on_image = 0 <= y < self._display.shape[0] and 0 <= x < self._display.shape[1]
        if event == cv2.EVENT_LBUTTONDOWN and is_on_image and not self._is_complete():
            self._points.append(ImagePoint(x=x / self._scale, y=y / self._scale))

    def undo(self) -> None:
        if self._points:
            self._points.pop()

    def get_points(self) -> list[ImagePoint] | None:
        """Return the points once all are marked and pass the check."""
        if not self._is_complete():
            return None
        try:
            self._check_points(self._points)
        except InvalidInputError:
            return None
        return list(self._points)

    def draw(self) -> Image:
        """Return the frame with the points, guides, magnifier and a text band below it."""
        canvas = np.asarray(
            cv2.copyMakeBorder(self._display, 0, TEXT_BAND_HEIGHT, 0, 0, cv2.BORDER_CONSTANT),
            dtype=np.uint8,
        )
        pixels = [self._to_display(point) for point in self._points]
        if len(pixels) > 1:
            is_closed = self._is_complete() and len(pixels) > 2
            cv2.polylines(canvas, [np.array(pixels)], is_closed, LINE_COLOR, 1, cv2.LINE_AA)
        for pixel in pixels:
            cv2.circle(canvas, pixel, 4, LINE_COLOR, 1, cv2.LINE_AA)
        self._draw_zoom(canvas)
        if not self._is_complete():
            label = self._labels[len(self._points)]
            self._draw_text(canvas, f"Click {label}", "U: undo, Esc: cancel", TEXT_COLOR)
            return canvas
        try:
            for guide in self._check_points(self._points):
                cv2.drawMarker(canvas, self._to_display(guide), GUIDE_COLOR, cv2.MARKER_CROSS, 24)
        except InvalidInputError as error:
            self._draw_text(canvas, str(error), "U: undo, Esc: cancel", ERROR_COLOR)
        else:
            keys = "Enter: save, U: undo, Esc: cancel"
            self._draw_text(canvas, self._confirm_text, keys, TEXT_COLOR)
        return canvas

    def _is_complete(self) -> bool:
        return len(self._points) == len(self._labels)

    def _draw_zoom(self, canvas: Image) -> None:
        """Show full-size pixels around the cursor, in the top corner away from it."""
        side = (2 * ZOOM_RADIUS + 1) * ZOOM
        if self._cursor is None or min(self._display.shape[:2]) < side:
            return
        height, width = self._image.shape[:2]
        x = min(max(round(self._cursor[0] / self._scale), 0), width - 1)
        y = min(max(round(self._cursor[1] / self._scale), 0), height - 1)
        top, left = max(0, y - ZOOM_RADIUS), max(0, x - ZOOM_RADIUS)
        bottom, right = min(height, y + ZOOM_RADIUS + 1), min(width, x + ZOOM_RADIUS + 1)
        padded = cv2.copyMakeBorder(
            self._image[top:bottom, left:right],
            top - (y - ZOOM_RADIUS),
            y + ZOOM_RADIUS + 1 - bottom,
            left - (x - ZOOM_RADIUS),
            x + ZOOM_RADIUS + 1 - right,
            cv2.BORDER_CONSTANT,
        )
        zoomed = cv2.resize(padded, (side, side), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(zoomed, (side // 2, side // 2), LINE_COLOR, cv2.MARKER_CROSS, 16)
        is_cursor_left = self._cursor[0] < canvas.shape[1] // 2
        column = canvas.shape[1] - side if is_cursor_left else 0
        canvas[:side, column : column + side] = zoomed

    def _to_display(self, point: ImagePoint) -> tuple[int, int]:
        return round(point.x * self._scale), round(point.y * self._scale)

    @staticmethod
    def _draw_text(canvas: Image, first: str, second: str, color: tuple[int, int, int]) -> None:
        bottom = canvas.shape[0]
        for text, y in ((first, bottom - 36), (second, bottom - 12)):
            cv2.putText(
                canvas, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
            )


def pick_points(picker: PointPicker) -> list[ImagePoint] | None:
    """Show the window until the user saves valid points. Return None when they cancel."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, picker.handle_mouse)
    try:
        while True:
            cv2.imshow(WINDOW, picker.draw())
            key = cv2.waitKey(20) & 0xFF
            is_closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            if key == KEY_ESCAPE or is_closed:
                return None
            if key == KEY_UNDO:
                picker.undo()
            if key == KEY_ENTER and (points := picker.get_points()) is not None:
                return points
    finally:
        cv2.destroyAllWindows()
