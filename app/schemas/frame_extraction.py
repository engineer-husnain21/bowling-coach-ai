from pathlib import Path

from pydantic import BaseModel, Field


class FrameExtractionInput(BaseModel):
    """A video file, with its real capture rate when the file's own rate is wrong."""

    video_path: Path
    capture_fps: float | None = Field(default=None, gt=0, allow_inf_nan=False)
