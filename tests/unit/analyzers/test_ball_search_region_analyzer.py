import cv2
import numpy as np
import pytest

from app.analyzers.ball_search_region_analyzer import BallSearchRegionAnalyzer
from app.analyzers.pitch_calibration_analyzer import PitchCalibrationAnalyzer
from app.schemas.ball_search_region import BallSearchRegion, BallSearchRegionInput
from app.schemas.marked_image import ImagePoint
from app.schemas.pitch_calibration import PitchCalibrationInput
from tests.unit.view_b_ball import END_Y, Delivery
from tests.unit.view_b_camera import FOCAL_LENGTH, HEIGHT, WIDTH, make_corners, project


def make_region() -> BallSearchRegion:
    calibration = PitchCalibrationAnalyzer().analyze(
        PitchCalibrationInput(corners=make_corners(), frame_width=WIDTH, frame_height=HEIGHT)
    )
    return BallSearchRegionAnalyzer(side_margin_meters=0.5, height_meters=3).analyze(
        BallSearchRegionInput(calibration=calibration, frame_width=WIDTH, frame_height=HEIGHT)
    )


def is_inside(region: BallSearchRegion, point: ImagePoint) -> bool:
    outline = np.array([(p.x, p.y) for p in region.outline], dtype=np.float32)
    return cv2.pointPolygonTest(outline, (point.x, point.y), False) >= 0


@pytest.mark.parametrize(
    "delivery",
    [
        Delivery(),
        Delivery(speed_kmh=75, bounce_y=10),
        Delivery(speed_kmh=140, bounce_y=18),
        Delivery(release_x=1.0, bounce_x=0.8, release_y=1.5),
    ],
)
def test_analyze_when_ball_flies_keeps_whole_flight_inside(delivery: Delivery) -> None:
    region = make_region()
    seconds = 0.0
    while (location := delivery.locate(seconds))[1] < END_Y:
        assert is_inside(region, project(*location))
        seconds += 0.01


@pytest.mark.parametrize(
    "point",
    [(WIDTH / 2, 20), (100, 300), (1800, 300), (100, 800)],
    ids=["sky", "trees left", "trees right", "outfield"],
)
def test_analyze_when_point_is_away_from_the_pitch_leaves_it_out(
    point: tuple[float, float],
) -> None:
    assert not is_inside(make_region(), ImagePoint(x=point[0], y=point[1]))


def test_analyze_when_ball_is_near_or_far_allows_its_size() -> None:
    region = make_region()
    near, far = (FOCAL_LENGTH * 0.072 / (5 + y) for y in (0, 20.12))

    assert region.min_ball_size < 0.6 * far
    assert region.max_ball_size > 1.5 * near


def test_analyze_when_region_leaves_the_frame_clips_it() -> None:
    for point in make_region().outline:
        assert 0 <= point.x <= WIDTH - 1
        assert 0 <= point.y <= HEIGHT - 1
