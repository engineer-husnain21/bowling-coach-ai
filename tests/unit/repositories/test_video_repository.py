import asyncio
from pathlib import Path

import cv2
import pytest

from app.core.exceptions import InvalidInputError, NotFoundError, VideoProcessingError
from app.repositories.video_repository import VideoRepository
from app.schemas.marked_image import ImagePoint
from tests.unit.factories import make_video


def test_get_video_path_when_file_exists_returns_it(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    path.touch()

    assert asyncio.run(VideoRepository(tmp_path).get_video_path(path)) == path


def test_get_video_path_when_file_is_missing_raises_error(tmp_path: Path) -> None:
    with pytest.raises(NotFoundError, match=r"missing\.mp4"):
        asyncio.run(VideoRepository(tmp_path).get_video_path(tmp_path / "missing.mp4"))


def test_save_video_when_video_is_slow_motion_creates_file_with_original_rate(
    tmp_path: Path,
) -> None:
    video = make_video(frame_count=4, fps=240)

    path = asyncio.run(VideoRepository(tmp_path / "new").save_video(video, "result"))

    assert path == tmp_path / "new" / "result.mp4"
    capture = cv2.VideoCapture(str(path))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 4
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(30)
    capture.release()


def test_save_report_when_called_writes_json(tmp_path: Path) -> None:
    metadata = make_video().metadata

    path = asyncio.run(VideoRepository(tmp_path).save_report(metadata, "report"))

    assert type(metadata).model_validate_json(path.read_text(encoding="utf-8")) == metadata


def test_get_first_frame_when_video_is_readable_returns_full_size_image(tmp_path: Path) -> None:
    repository = VideoRepository(tmp_path)
    path = asyncio.run(repository.save_video(make_video(), "clip"))

    assert asyncio.run(repository.get_first_frame(path)).shape == (48, 64, 3)


def test_get_first_frame_when_file_is_not_a_video_raises_error(tmp_path: Path) -> None:
    path = tmp_path / "notes.mp4"
    path.write_text("not a video", encoding="utf-8")

    with pytest.raises(VideoProcessingError):
        asyncio.run(VideoRepository(tmp_path).get_first_frame(path))


def test_find_marks_when_saved_for_the_video_loads_them(tmp_path: Path) -> None:
    repository = VideoRepository(tmp_path)
    point = ImagePoint(x=1, y=2)
    path = asyncio.run(repository.save_report(point, "clip_marks"))

    assert asyncio.run(repository.find_marks(None, "clip_marks", ImagePoint)) == point
    assert asyncio.run(repository.find_marks(path, "other", ImagePoint)) == point


def test_find_marks_when_nothing_was_saved_returns_none(tmp_path: Path) -> None:
    assert asyncio.run(VideoRepository(tmp_path).find_marks(None, "clip", ImagePoint)) is None


def test_find_marks_when_given_file_is_missing_or_invalid_raises_error(tmp_path: Path) -> None:
    repository = VideoRepository(tmp_path)
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{}", encoding="utf-8")

    with pytest.raises(NotFoundError):
        asyncio.run(repository.find_marks(tmp_path / "missing.json", "clip", ImagePoint))
    with pytest.raises(InvalidInputError):
        asyncio.run(repository.find_marks(invalid, "clip", ImagePoint))


def test_save_image_when_called_writes_readable_png(tmp_path: Path) -> None:
    image = make_video().frames[2].image

    path = asyncio.run(VideoRepository(tmp_path).save_image(image, "map"))

    assert path == tmp_path / "map.png"
    assert (cv2.imread(str(path)) == image).all()
