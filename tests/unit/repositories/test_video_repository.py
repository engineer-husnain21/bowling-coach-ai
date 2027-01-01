import asyncio
from pathlib import Path

import cv2
import pytest

from app.core.exceptions import NotFoundError, VideoProcessingError
from app.repositories.video_repository import VideoRepository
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
