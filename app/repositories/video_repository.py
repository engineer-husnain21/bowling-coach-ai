import asyncio
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, ValidationError

from app.core.exceptions import InvalidInputError, NotFoundError, VideoProcessingError
from app.schemas.video import Image, Video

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

    async def get_first_frame(self, path: Path) -> Image:
        """Return the first frame at full size."""
        return await asyncio.to_thread(self._read_first_frame, path)

    async def find_marks[TMarks: BaseModel](
        self, path: Path | None, name: str, marks_type: type[TMarks]
    ) -> TMarks | None:
        """Load points saved by a marking tool.

        Without a path, `<name>.json` in the outputs folder is used, and None means it is missing.
        """
        source = path or self._outputs_dir / f"{name}.json"
        if not await asyncio.to_thread(source.is_file):
            if path is None:
                return None
            raise NotFoundError(f"Marked points not found: {path}")
        return await self._load_json(source, marks_type)

    async def load_report[TReport: BaseModel](
        self, path: Path, report_type: type[TReport]
    ) -> TReport:
        """Load a report saved by an earlier analysis."""
        if not await asyncio.to_thread(path.is_file):
            raise NotFoundError(f"Report not found: {path}")
        return await self._load_json(path, report_type)

    async def save_video(self, video: Video, name: str) -> Path:
        """Save the video as `<name>.mp4`, replacing an older result.

        It plays at the original file's rate, so slow-motion videos stay in slow motion.
        """
        return await asyncio.to_thread(self._write_video, video, self._outputs_dir / f"{name}.mp4")

    async def save_image(self, image: Image, name: str) -> Path:
        """Save the image as `<name>.png`, replacing an older result."""
        return await asyncio.to_thread(self._write_image, image, self._outputs_dir / f"{name}.png")

    async def save_audio(self, audio: bytes, name: str) -> Path:
        """Save the audio as `<name>.mp3`, replacing an older result."""
        return await asyncio.to_thread(self._write_bytes, audio, self._outputs_dir / f"{name}.mp3")

    async def save_report(self, report: BaseModel, name: str) -> Path:
        """Save the report as `<name>.json`, replacing an older result."""
        return await asyncio.to_thread(
            self._write_report, report, self._outputs_dir / f"{name}.json"
        )

    @staticmethod
    async def _load_json[TModel: BaseModel](path: Path, model_type: type[TModel]) -> TModel:
        text = await asyncio.to_thread(path.read_text, encoding="utf-8")
        try:
            return model_type.model_validate_json(text)
        except ValidationError as error:
            raise InvalidInputError(
                f"{path} is not a valid {model_type.__name__} file. "
                "It may come from an older version."
            ) from error

    @staticmethod
    def _read_first_frame(path: Path) -> Image:
        capture = cv2.VideoCapture(str(path))
        try:
            is_read, image = capture.read()
        finally:
            capture.release()
        if not is_read:
            raise VideoProcessingError(f"Could not read video: {path}")
        return np.asarray(image, dtype=np.uint8)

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
    def _write_image(image: Image, path: Path) -> Path:
        _, encoded = cv2.imencode(".png", image)
        return VideoRepository._write_bytes(encoded.tobytes(), path)

    @staticmethod
    def _write_bytes(content: bytes, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    @staticmethod
    def _write_report(report: BaseModel, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return path
