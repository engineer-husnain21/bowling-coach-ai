"""Command line arguments shared by the analysis scripts."""

import argparse
import math
from pathlib import Path

from app.schemas.pose_frame import BowlingArm


def parse_positive_number(text: str) -> float:
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive number, not {text!r}")
    return number


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("video", type=Path, help="path to the video file")
    parser.add_argument(
        "--arm",
        type=BowlingArm,
        choices=list(BowlingArm),
        default=BowlingArm.RIGHT,
        help="bowling arm (default: right)",
    )
    parser.add_argument(
        "--capture-fps",
        type=parse_positive_number,
        help="real capture rate of a slow-motion video (default: CAPTURE_FPS, then the file's fps)",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="where to save results (default: OUTPUTS_DIR)"
    )
