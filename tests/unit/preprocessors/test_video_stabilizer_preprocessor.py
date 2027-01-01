import itertools

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from app.preprocessors.video_stabilizer_preprocessor import VideoStabilizerPreprocessor
from app.schemas.video import Video, VideoFrame, VideoMetadata
from tests.unit.factories import make_video

WIDTH, HEIGHT, MARGIN = 240, 180, 60
Offsets = NDArray[np.float64]


def make_moving_video(offsets: Offsets, fps: float = 30.0) -> Video:
    """Film one textured scene with the camera placed at each (x, y) offset."""
    noise = np.random.default_rng(0).integers(
        0, 256, (HEIGHT + 2 * MARGIN, WIDTH + 2 * MARGIN, 3), dtype=np.uint8
    )
    scene = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 3), None, 0, 255, cv2.NORM_MINMAX)
    frames = []
    for index, (x, y) in enumerate(offsets):
        shift = np.array([[1, 0, -MARGIN - x], [0, 1, -MARGIN - y]], dtype=np.float64)
        image = cv2.warpAffine(scene, shift, (WIDTH, HEIGHT))
        frames.append(VideoFrame(index=index, image=np.asarray(image, dtype=np.uint8)))
    metadata = VideoMetadata(
        fps=fps, file_fps=30.0, width=WIDTH, height=HEIGHT, frame_count=len(frames)
    )
    return Video(metadata=metadata, frames=frames)


def measure_steps(video: Video) -> Offsets:
    """Measure the shift between neighbouring frames without using the stabilizer's method."""
    grays = [
        cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)[30:-30, 30:-30].astype(np.float64)
        for frame in video.frames
    ]
    window = cv2.createHanningWindow((grays[0].shape[1], grays[0].shape[0]), cv2.CV_64F)
    return np.array([cv2.phaseCorrelate(a, b, window)[0] for a, b in itertools.pairwise(grays)])


def test_process_when_camera_shakes_reduces_motion() -> None:
    video = make_moving_video(np.random.default_rng(1).uniform(-6, 6, (20, 2)))

    stabilized = VideoStabilizerPreprocessor(smoothing_seconds=10 / 30).process(video)

    shake_before = np.abs(measure_steps(video)[4:-4]).mean()
    shake_after = np.abs(measure_steps(stabilized)[4:-4]).mean()
    assert shake_after < 0.35 * shake_before


def test_process_when_frame_rate_is_higher_uses_more_frames() -> None:
    offsets = np.random.default_rng(1).uniform(-6, 6, (40, 2))
    stabilizer = VideoStabilizerPreprocessor(smoothing_seconds=0.05)

    shake = {
        fps: np.abs(
            measure_steps(stabilizer.process(make_moving_video(offsets, fps)))[12:-12]
        ).mean()
        for fps in (30.0, 240.0)
    }

    assert shake[240.0] < 0.5 * shake[30.0]


def test_process_when_camera_pans_steadily_keeps_the_pan() -> None:
    offsets = np.column_stack([np.arange(20) * 2.0, np.zeros(20)])

    stabilized = VideoStabilizerPreprocessor(smoothing_seconds=5 / 30).process(
        make_moving_video(offsets)
    )

    steps = measure_steps(stabilized)
    assert steps[:, 0] == pytest.approx(-2.0, abs=0.3)
    assert steps[:, 1] == pytest.approx(0.0, abs=0.3)


def test_process_when_frames_have_no_texture_returns_them_unchanged() -> None:
    video = make_video(frame_count=4)

    stabilized = VideoStabilizerPreprocessor(smoothing_seconds=5 / 30).process(video)

    assert stabilized.metadata == video.metadata
    for before, after in zip(video.frames, stabilized.frames, strict=True):
        assert after.index == before.index
        assert np.array_equal(after.image, before.image)


def test_process_when_video_has_one_frame_returns_it_unchanged() -> None:
    video = make_video(frame_count=1)

    stabilized = VideoStabilizerPreprocessor(smoothing_seconds=5 / 30).process(video)

    assert np.array_equal(stabilized.frames[0].image, video.frames[0].image)
