from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.exceptions import InvalidInputError, VideoProcessingError
from app.preprocessors.frame_extraction_preprocessor import FrameExtractionPreprocessor


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    """Write a tiny synthetic video: 5 frames, 160x80, 25 fps."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 25.0, (160, 80))
    for index in range(5):
        writer.write(np.full((80, 160, 3), index * 40, dtype=np.uint8))
    writer.release()
    return path


def test_process_when_video_is_small_keeps_size_and_order(video_path: Path) -> None:
    video = FrameExtractionPreprocessor(max_frame_side=640, max_frame_count=10).process(video_path)

    assert video.metadata.model_dump() == {
        "fps": 25.0,
        "width": 160,
        "height": 80,
        "frame_count": 5,
    }
    assert [frame.index for frame in video.frames] == [0, 1, 2, 3, 4]
    levels = [float(frame.image.mean()) for frame in video.frames]
    assert levels == pytest.approx([0, 40, 80, 120, 160], abs=5)


def test_process_when_video_is_large_shrinks_and_keeps_aspect_ratio(video_path: Path) -> None:
    video = FrameExtractionPreprocessor(max_frame_side=40, max_frame_count=10).process(video_path)

    assert (video.metadata.width, video.metadata.height) == (40, 20)
    assert video.frames[0].image.shape == (20, 40, 3)


def test_process_when_video_is_too_long_raises_error(video_path: Path) -> None:
    extractor = FrameExtractionPreprocessor(max_frame_side=640, max_frame_count=4)

    with pytest.raises(InvalidInputError, match="more than 4 frames"):
        extractor.process(video_path)


def test_process_when_file_is_not_a_video_raises_error(tmp_path: Path) -> None:
    path = tmp_path / "notes.mp4"
    path.write_text("not a video", encoding="utf-8")

    with pytest.raises(VideoProcessingError):
        FrameExtractionPreprocessor(max_frame_side=640, max_frame_count=10).process(path)
