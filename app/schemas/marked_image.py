from pydantic import BaseModel, Field

from app.core.exceptions import InvalidInputError

# Resizing rounds to whole pixels, so the two shapes may differ slightly.
MAX_ASPECT_RATIO_DIFFERENCE = 0.01


class ImagePoint(BaseModel):
    """A position in an image, in pixels. The y axis points down."""

    x: float
    y: float


class MarkedImage(BaseModel):
    """Base for points a user marked, with the size of the image they were marked on."""

    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)

    def to_frame(self, point: ImagePoint, frame_width: int, frame_height: int) -> ImagePoint:
        """Move a marked point to a resized copy of the same video."""
        scale_x = frame_width / self.image_width
        scale_y = frame_height / self.image_height
        if abs(scale_x / scale_y - 1) > MAX_ASPECT_RATIO_DIFFERENCE:
            raise InvalidInputError(
                "The points were marked on an image with a different shape than the video"
            )
        return ImagePoint(x=point.x * scale_x, y=point.y * scale_y)
