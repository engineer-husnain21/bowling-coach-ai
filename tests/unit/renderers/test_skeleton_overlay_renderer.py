import numpy as np

from app.renderers.skeleton_overlay_renderer import (
    ARM_COLOR,
    SkeletonOverlayRenderer,
)
from app.renderers.text import OUTLINE_COLOR, TEXT_COLOR
from app.schemas.arm_action import ElbowAngle
from app.schemas.pose_frame import BowlingArm, PoseFrame
from app.schemas.video import Video
from tests.unit.factories import SHOULDER, make_arm_pose, make_video


def render(
    video: Video,
    poses: list[PoseFrame],
    angles: list[ElbowAngle] | None = None,
    release: int | None = None,
) -> Video:
    renderer = SkeletonOverlayRenderer(min_keypoint_confidence=0.5)
    return renderer.render(video, poses, BowlingArm.RIGHT, angles or [], release)


def test_render_when_pose_is_present_draws_bowling_arm() -> None:
    video = make_video(frame_count=1, width=400, height=400)

    result = render(video, [make_arm_pose(0, raise_degrees=0)])

    x, y = round(SHOULDER[0]) + 25, round(SHOULDER[1])
    assert tuple(result.frames[0].image[y, x]) == ARM_COLOR


def test_render_when_called_does_not_change_input_frames() -> None:
    video = make_video(frame_count=1, width=400, height=400)
    original = video.frames[0].image.copy()

    render(video, [make_arm_pose(0, raise_degrees=0)], release=0)

    assert np.array_equal(video.frames[0].image, original)


def test_render_when_keypoints_are_uncertain_or_missing_draws_nothing() -> None:
    video = make_video(frame_count=2, width=400, height=400)

    result = render(video, [make_arm_pose(0, 0, confidence=0.2), PoseFrame(frame_index=1)])

    for before, after in zip(video.frames, result.frames, strict=True):
        assert np.array_equal(before.image, after.image)


def test_render_when_release_is_known_labels_only_that_frame() -> None:
    video = make_video(frame_count=3, width=400, height=400)

    result = render(video, [], release=1)

    changed = [
        not np.array_equal(before.image, after.image)
        for before, after in zip(video.frames, result.frames, strict=True)
    ]
    assert changed == [False, True, False]


def test_render_when_elbow_angle_is_known_adds_text() -> None:
    video = make_video(frame_count=1, width=400, height=400)
    poses = [make_arm_pose(0, raise_degrees=0)]

    without_angle = render(video, poses)
    with_angle = render(video, poses, [ElbowAngle(frame_index=0, angle_degrees=165.0)])

    assert not np.array_equal(without_angle.frames[0].image, with_angle.frames[0].image)


def test_render_when_text_is_drawn_centers_outline_on_it() -> None:
    video = make_video(frame_count=2, width=720, height=720)

    image = render(video, [], release=1).frames[1].image

    text_columns = np.flatnonzero((image == TEXT_COLOR).all(axis=2).any(axis=0))
    outline_columns = np.flatnonzero((image == OUTLINE_COLOR).all(axis=2).any(axis=0))
    assert abs(text_columns[0] - outline_columns[0]) <= 5
    assert abs(text_columns[-1] - outline_columns[-1]) <= 5
