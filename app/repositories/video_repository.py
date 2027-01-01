import asyncio
from pathlib import Path

import cv2
from pydantic import BaseModel

from app.core.exceptions import NotFoundError, VideoProcessingError
from app.schemas.video import Video

VIDEO_CODEC = "mp4v"


class VideoRepository:
    """Finds input videos and saves annotated videos and reports."""

    def __init__(self, outputs_dir: Path) -> None:
        self._outputs_dir = outputs_dir

    async def get_video_path(self, path: Path) -> Path:
        """Return the path when it points to a file, otherwise raise NotFoundError."""
        if not await asyncio.to_thread(path.is_file):
            raise NotFoundError(f"Video file not found: {path}")
        return path

    async def save_video(self, video: Video, name: str) -> Path:
        """Save the video as `<name>.mp4`, replacing an older result.

        It plays at the original file's rate, so slow-motion videos stay in slow motion.
        """
        return await asyncio.to_thread(self._write_video, video, self._outputs_dir / f"{name}.mp4")

    async def save_report(self, report: BaseModel, name: str) -> Path:
        """Save the report as `<name>.json`, replacing an older result."""
        return await asyncio.to_thread(
            self._write_report, report, self._outputs_dir / f"{name}.json"
        )

    @staticmethod
    def _write_video(video: Video, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        size = (video.metadata.width, video.metadata.height)
        codec = cv2.VideoWriter.fourcc(*VIDEO_CODEC)
        writer = cv2.VideoWriter(str(path), codec, video.metadata.file_fps, size)
        try:
            if not writer.isOpened():
                raise VideoProcessingError(f"Could not write video: {path}")
            for frame in video.frames:
                writer.write(frame.image)
        finally:
            writer.release()
        return path

    @staticmethod
    def _write_report(report: BaseModel, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return path
