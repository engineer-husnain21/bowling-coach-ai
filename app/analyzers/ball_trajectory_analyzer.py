from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.analyzers.base_analyzer import BaseAnalyzer
from app.analyzers.kalman_filter import KalmanFilter
from app.schemas.ball import (
    BallFrame,
    BallPosition,
    BallTrajectoryInput,
    BallTrajectoryOutput,
)

Array = NDArray[np.float64]

# Lengths are fractions of the frame height, and speeds are in frame heights per second.
MAX_START_SPEED = 2.0
START_TOLERANCE = 0.01
MIN_GATE = 0.008
GATE_ERRORS = 3.0
MAX_BOUNCE_TURN = 1.5
MIN_TRAVEL = 0.04
STILL_RADIUS = 0.004

MAX_STILL_SECONDS = 0.15
MAX_START_GAP_FRAMES = 3
MAX_MISSED_SECONDS = 0.1
MIN_DETECTIONS = 6


@dataclass(frozen=True)
class _Track:
    """Detections that follow one moving object."""

    frames: tuple[int, ...]
    points: Array
    confidence: float

    def is_moving_ball(self) -> bool:
        travel = float(np.linalg.norm(np.ptp(self.points, axis=0)))
        return len(self.frames) >= MIN_DETECTIONS and travel >= MIN_TRAVEL


class BallTrajectoryAnalyzer(BaseAnalyzer[BallTrajectoryInput, BallTrajectoryOutput]):
    """Finds the ball path in view B among true and false detections.

    A Kalman filter predicts where the ball should be next, which rejects false detections and
    fills missed frames. Objects that stay in place, such as a helmet or the stumps, are ignored,
    which needs a still camera.
    """

    def analyze(self, data: BallTrajectoryInput) -> BallTrajectoryOutput:
        data = self._remove_still_objects(data)
        tracks = [track for track in self._find_tracks(data) if track.is_moving_ball()]
        if not tracks:
            return BallTrajectoryOutput()
        track = max(tracks, key=lambda item: item.confidence)
        return BallTrajectoryOutput(positions=self._smooth(track, data))

    @staticmethod
    def _remove_still_objects(data: BallTrajectoryInput) -> BallTrajectoryInput:
        """Drop detections that keep appearing in one spot, which a ball in flight never does."""
        frames = np.array([frame.frame_index for frame in data.frames for _ in frame.detections])
        points = np.array([(ball.x, ball.y) for frame in data.frames for ball in frame.detections])

        def is_still(x: float, y: float) -> bool:
            is_near = (
                np.hypot(points[:, 0] - x, points[:, 1] - y) < STILL_RADIUS * data.frame_height
            )
            limit = max(MAX_STILL_SECONDS * data.fps, MIN_DETECTIONS)
            return bool(len(np.unique(frames[is_near])) > limit)

        return data.model_copy(
            update={
                "frames": [
                    BallFrame(
                        frame_index=frame.frame_index,
                        detections=[b for b in frame.detections if not is_still(b.x, b.y)],
                    )
                    for frame in data.frames
                ]
            }
        )

    def _find_tracks(self, data: BallTrajectoryInput) -> list[_Track]:
        """Start a track from every pair of detections that could be one ball, and follow it."""
        tracks: list[_Track] = []
        used: set[tuple[int, int]] = set()
        for start, first_frame in enumerate(data.frames):
            for first in range(len(first_frame.detections)):
                for next_frame in data.frames[start + 1 : start + 1 + MAX_START_GAP_FRAMES]:
                    for second in range(len(next_frame.detections)):
                        pair = [(first_frame, first), (next_frame, second)]
                        if all((frame.frame_index, item) in used for frame, item in pair):
                            continue
                        members = self._follow(pair, data)
                        if len(members) < MIN_DETECTIONS:
                            continue
                        used.update((frame.frame_index, item) for frame, item in members)
                        tracks.append(self._to_track(members, data.frame_height))
        return tracks

    def _follow(
        self, pair: list[tuple[BallFrame, int]], data: BallTrajectoryInput
    ) -> list[tuple[BallFrame, int]]:
        (first_frame, _), (second_frame, _) = pair
        first, second = (self._get_point(frame, item, data.frame_height) for frame, item in pair)
        seconds = (second_frame.frame_index - first_frame.frame_index) / data.fps
        if np.linalg.norm(second - first) > MAX_START_SPEED * seconds + START_TOLERANCE:
            return []
        kalman = KalmanFilter(first, second, seconds)
        members = list(pair)
        last_index = second_frame.frame_index
        for frame in data.frames:
            if frame.frame_index <= last_index:
                continue
            missed_seconds = (frame.frame_index - members[-1][0].frame_index) / data.fps
            if missed_seconds > max(MAX_MISSED_SECONDS, 2 / data.fps):
                break
            kalman.predict((frame.frame_index - last_index) / data.fps)
            last_index = frame.frame_index
            if not frame.detections:
                continue
            points = [
                self._get_point(frame, item, data.frame_height)
                for item in range(len(frame.detections))
            ]
            distances = [float(np.linalg.norm(point - kalman.state[0])) for point in points]
            nearest = int(np.argmin(distances))
            # A bounce since the last detection moves the ball away from the prediction.
            gate = max(MIN_GATE, GATE_ERRORS * kalman.get_position_error())
            if distances[nearest] <= gate + MAX_BOUNCE_TURN * missed_seconds:
                kalman.update(points[nearest])
                members.append((frame, nearest))
        return members

    def _smooth(self, track: _Track, data: BallTrajectoryInput) -> list[BallPosition]:
        measured = dict(zip(track.frames, track.points, strict=True))
        frames = range(track.frames[0], track.frames[-1] + 1)
        path = KalmanFilter.smooth([measured.get(frame) for frame in frames], 1 / data.fps)
        return [
            BallPosition(
                frame_index=frame,
                x=float(point[0]) * data.frame_height,
                y=float(point[1]) * data.frame_height,
                is_detected=frame in measured,
            )
            for frame, point in zip(frames, path, strict=True)
        ]

    @staticmethod
    def _get_point(frame: BallFrame, item: int, frame_height: int) -> Array:
        detection = frame.detections[item]
        return np.array([detection.x, detection.y]) / frame_height

    def _to_track(self, members: list[tuple[BallFrame, int]], frame_height: int) -> _Track:
        return _Track(
            frames=tuple(frame.frame_index for frame, _ in members),
            points=np.array([self._get_point(*member, frame_height) for member in members]),
            confidence=sum(frame.detections[item].confidence for frame, item in members),
        )
