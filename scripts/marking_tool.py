"""The command line flow shared by the marking tools: open a video, mark points, save them."""

import argparse
import asyncio
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel

from app.core.config import get_settings
from app.core.exceptions import BowlingCoachError
from app.core.logging import configure_logging, get_logger
from app.repositories.video_repository import VideoRepository
from app.schemas.marked_image import ImagePoint
from app.schemas.video import Image
from scripts.point_picker import PointPicker, pick_points

logger = get_logger("marking_tool")


def run_marking_tool(
    argv: Sequence[str] | None,
    description: str,
    result_name: str,
    build_picker: Callable[[Image], PointPicker],
    build_result: Callable[[list[ImagePoint], Image], BaseModel],
) -> int:
    """Mark the first frame of a video and save `<video name>_<result name>.json`."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("video", type=Path, help="path to the video file")
    parser.add_argument(
        "--output-dir", type=Path, help="where to save the points (default: OUTPUTS_DIR)"
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    repository = VideoRepository(args.output_dir or settings.outputs_dir)

    async def mark_video() -> Path | None:
        video_path = await repository.get_video_path(args.video)
        image = await repository.get_first_frame(video_path)
        points = pick_points(build_picker(image))
        if points is None:
            return None
        return await repository.save_report(
            build_result(points, image), f"{video_path.stem}_{result_name}"
        )

    try:
        saved = asyncio.run(mark_video())
    except BowlingCoachError as error:
        logger.error("%s", error)
        return 1
    if saved is None:
        logger.warning("Cancelled. Nothing was saved.")
        return 1
    logger.info("Saved %s", saved)
    return 0
