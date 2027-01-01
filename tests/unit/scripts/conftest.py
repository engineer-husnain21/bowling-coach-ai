from collections.abc import Callable

import cv2
import pytest

NO_KEY = 255
Action = tuple[int, int] | int
Perform = Callable[[list[Action]], None]


@pytest.fixture
def perform(monkeypatch: pytest.MonkeyPatch) -> Perform:
    """Replace the window with one that plays back clicks (tuples) and keys (numbers)."""

    def start(actions: list[Action]) -> None:
        remaining = iter(actions)
        callbacks: list[Callable[[int, int, int, int, None], None]] = []

        def wait_key(_: int) -> int:
            action = next(remaining)
            if isinstance(action, int):
                return action
            callbacks[0](cv2.EVENT_LBUTTONDOWN, *action, 0, None)
            return NO_KEY

        monkeypatch.setattr(cv2, "namedWindow", lambda *_: None)
        monkeypatch.setattr(cv2, "imshow", lambda *_: None)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1.0)
        monkeypatch.setattr(cv2, "setMouseCallback", lambda _, callback: callbacks.append(callback))
        monkeypatch.setattr(cv2, "waitKey", wait_key)

    return start
