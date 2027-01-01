import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

Image = NDArray[np.uint8]


class VideoMetadata(BaseModel):
    """Properties of a video after it has been read.

    `fps` is how many frames were captured per real second. Use it for every time calculation.
    `file_fps` is the playback rate stored in the file, which is lower for slow-motion videos.
    """

    fps: float = Field(gt=0)
    file_fps: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_count: int = Field(gt=0)


class VideoFrame(BaseModel):
    """One BGR image and its position in the video."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: int = Field(ge=0)
    image: Image


class Video(BaseModel):
    """A decoded video held in memory."""

    metadata: VideoMetadata
    frames: list[VideoFrame]
