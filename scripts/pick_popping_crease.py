"""Mark two points on the popping crease in a view A video (filmed side-on).

Usage: uv run python scripts/pick_popping_crease.py path/to/video.mp4

Click the edge of the line nearer the bowler's stumps, because that edge decides a no-ball. Choose
points on both sides of where the front foot lands, as far apart as you can see clearly.
"""

import sys
from collections.abc import Sequence

from app.schemas.marked_image import ImagePoint
from app.schemas.no_ball import PoppingCrease
from app.schemas.video import Image
from scripts.marking_tool import run_marking_tool
from scripts.point_picker import PointPicker

LABELS = (
    "the popping crease, on the edge nearer the bowler's stumps",
    "the same edge again, as far away as possible",
)


def build_crease(points: list[ImagePoint], image: Image) -> PoppingCrease:
    height, width = image.shape[:2]
    first, second = points
    return PoppingCrease(first=first, second=second, image_width=width, image_height=height)


def build_picker(image: Image) -> PointPicker:
    def check_crease(points: list[ImagePoint]) -> list[ImagePoint]:
        """Raise InvalidInputError when the line cannot be used. There are no guides to draw."""
        build_crease(points, image).get_x_at(points[0].y)
        return []

    return PointPicker(image, LABELS, check_crease, "Is the line on the edge of the crease?")


def main(argv: Sequence[str] | None = None) -> int:
    return run_marking_tool(
        argv,
        description="Mark the popping crease on a view A video.",
        result_name="popping_crease",
        build_picker=build_picker,
        build_result=build_crease,
    )


if __name__ == "__main__":
    sys.exit(main())
