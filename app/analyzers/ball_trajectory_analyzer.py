from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.analyzers.base_analyzer import BaseAnalyzer
from app.analyzers.kalman_filter import KalmanFilter
from app.schemas.ball import (
    BallBounce,
    BallFrame,
    BallPosition,
    BallTrajectoryInput,
    BallTrajectoryOutput,
)
from app.schemas.marked_image import ImagePoint

Array = NDArray[np.float64]

# Lengths are fractions of the frame height, and speeds are in frame heights per second.
MAX_START_SPEED = 2.0
START_TOLERANCE = 0.01
MIN_GATE = 0.008
GATE_ERRORS = 3.0
MAX_BOUNCE_TURN = 1.5
MAX_SIZE_CHANGE = 2.0
MIN_TRAVEL = 0.04
STILL_RADIUS = 0.004

# The ball gets smaller as it flies away from the camera. This is how fast its distance grows,
# as a share of the first distance per second. A running bowler stays below it.
MIN_DISTANCE_GROWTH = 1.0

# Share of short steps that continue in the direction of the step before. A bounce turns only one.
MIN_STEADY_SHARE = 0.7
STEP_SECONDS = 0.035

MAX_STILL_SECONDS = 0.15
MAX_START_GAP_FRAMES = 3
MAX_MISSED_SECONDS = 0.1
MIN_DETECTIONS = 6
MIN_TRACK_SECONDS = 0.15

BOUNCE_WINDOW_SECONDS = 0.15
MIN_BOUNCE_WINDOW_FRAMES = 4
MIN_POINTS_PER_SIDE = 3
MIN_BOUNCE_TURN = 0.2
MIN_TURN_ERRORS = 4.0
MIN_FIT_ERROR = 0.0005
BOUNCE_STEP_FRAMES = 0.1


@dataclass(frozen=True)
class _Track:
    """Detections that follow one moving object."""

    frames: tuple[int, ...]
    points: Array
    sizes: Array
    confidence: float

    def is_ball(self, fps: float) -> bool:
        """Check that the object flies down the pitch: for long enough, steadily and away."""
        travel = float(np.linalg.norm(np.ptp(self.points, axis=0)))
        return (
            len(self.frames) >= MIN_DETECTIONS
            and self.frames[-1] - self.frames[0] >= MIN_TRACK_SECONDS * fps
            and travel >= MIN_TRAVEL
            and self._measure_distance_growth(fps) >= MIN_DISTANCE_GROWTH
            and self._measure_steadiness(fps) >= MIN_STEADY_SHARE
        )

    def _measure_distance_growth(self, fps: float) -> float:
        """Distance from the camera is proportional to one divided by the size in the image."""
        seconds = (np.array(self.frames) - self.frames[0]) / fps
        growth, first = np.polyfit(seconds, 1 / np.maximum(self.sizes, 1e-6), 1)
        return float(growth / first) if first > 0 else 0.0

    def _measure_steadiness(self, fps: float) -> float:
        stride = max(1, round(STEP_SECONDS * fps))
        steps = np.diff(self.points[::stride], axis=0)
        if len(steps) < 2:
            return 1.0
        return float(np.mean(np.sum(steps[1:] * steps[:-1], axis=1) > 0))


class BallTrajectoryAnalyzer(BaseAnalyzer[BallTrajectoryInput, BallTrajectoryOutput]):
    """Finds the ball path in view B among true and false detections, and the first bounce.

    A Kalman filter predicts where the ball should be next, which rejects false detections and
    fills missed frames. Objects that stay in place, such as a helmet or the stumps, are ignored,
    which needs a still camera. Only an object that moves steadily down the pitch is accepted.
    """

    def analyze(self, data: BallTrajectoryInput) -> BallTrajectoryOutput:
        data = self._remove_still_objects(data)
        tracks = self._find_tracks(data)
        if not tracks:
            return BallTrajectoryOutput()
        track = max(tracks, key=lambda item: item.confidence)
        bounce = self._find_bounce(track, data.fps)
        return BallTrajectoryOutput(
            positions=self._smooth(track, bounce, data),
            bounce=self._to_bounce(bounce, data.frame_height),
        )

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
        """Follow every pair of detections that could be one ball, and keep the ball-like tracks."""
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
                        while members:
                            track = self._to_track(members, data.frame_height)
                            if track.is_ball(data.fps):
                                used.update((frame.frame_index, item) for frame, item in members)
                                tracks.append(track)
                                break
                            members = self._cut_at_last_gap(members)
        return tracks

    @staticmethod
    def _cut_at_last_gap(members: list[tuple[BallFrame, int]]) -> list[tuple[BallFrame, int]]:
        """Return the part before the last missed frame, or nothing when no frame was missed.

        When the ball disappears at the batter, its track can continue on something else there.
        """
        for index in range(len(members) - 1, 0, -1):
            if members[index][0].frame_index - members[index - 1][0].frame_index > 1:
                return members[:index] if index >= MIN_DETECTIONS else []
        return []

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
            last_frame, last_item = members[-1]
            last_size = last_frame.detections[last_item].size
            similar = [
                item
                for item, ball in enumerate(frame.detections)
                if last_size / MAX_SIZE_CHANGE <= ball.size <= last_size * MAX_SIZE_CHANGE
            ]
            if not similar:
                continue
            points = [self._get_point(frame, item, data.frame_height) for item in similar]
            distances = [float(np.linalg.norm(point - kalman.state[0])) for point in points]
            nearest = int(np.argmin(distances))
            # A bounce since the last detection moves the ball away from the prediction.
            gate = max(MIN_GATE, GATE_ERRORS * kalman.get_position_error())
            if distances[nearest] <= gate + MAX_BOUNCE_TURN * missed_seconds:
                kalman.update(points[nearest])
                members.append((frame, similar[nearest]))
        return members

    def _find_bounce(self, track: _Track, fps: float) -> tuple[float, Array] | None:
        """Return the exact frame and position of the first bounce.

        Seen from behind, the falling ball moves down the image until it bounces and then moves
        up at once. A curve with one sharp bend is fitted around each point to find that moment.
        """
        frames = np.array(track.frames, dtype=np.float64)
        window = max(BOUNCE_WINDOW_SECONDS * fps, MIN_BOUNCE_WINDOW_FRAMES)
        candidates: list[float] = []
        for frame in frames:
            if self._is_bounce(frames, track.points, frame, window, fps):
                candidates.append(float(frame))
            elif candidates:
                break
        if not candidates:
            return None
        center = (candidates[0] + candidates[-1]) / 2
        near = np.abs(frames - center) <= window
        fits = []
        for moment in np.arange(candidates[0] - 1, candidates[-1] + 1, BOUNCE_STEP_FRAMES):
            fit, error = self._fit_bend(frames[near], track.points[near], float(moment))
            fits.append((float(error.sum()), float(moment), fit[0]))
        _, exact_frame, position = min(fits, key=lambda item: item[0])
        return exact_frame, position

    def _is_bounce(
        self, frames: Array, points: Array, frame: float, window: float, fps: float
    ) -> bool:
        near = np.abs(frames - frame) <= window
        before, after = np.sum(frames[near] < frame), np.sum(frames[near] > frame)
        if min(before, after) < MIN_POINTS_PER_SIDE:
            return False
        fit, error = self._fit_bend(frames[near], points[near], frame)
        speed_before, turn = fit[1, 1] * fps, fit[3, 1] * fps
        if not speed_before > 0 > speed_before + turn:
            return False
        # Random pixel errors also bend the curve, so the turn must be much larger than that.
        turn_weights = np.linalg.pinv(self._build_design(frames[near] - frame))[3]
        freedom = max(len(turn_weights) - 4, 1)
        fit_error = max(float(np.sqrt(error[1] / freedom)), MIN_FIT_ERROR)
        turn_error = fit_error * float(np.linalg.norm(turn_weights)) * fps
        return bool(-turn > max(MIN_BOUNCE_TURN, MIN_TURN_ERRORS * turn_error))

    @classmethod
    def _fit_bend(cls, frames: Array, points: Array, moment: float) -> tuple[Array, Array]:
        """Fit a parabola whose slope changes at `moment`.

        The rows of the fit are position, slope before, curvature and change of slope. Also
        returns the squared error for x and y.
        """
        design = cls._build_design(frames - moment)
        fit = np.linalg.pinv(design) @ points
        return fit, np.sum((design @ fit - points) ** 2, axis=0)

    @staticmethod
    def _build_design(offset: Array) -> Array:
        return np.column_stack([np.ones_like(offset), offset, offset**2, np.maximum(offset, 0.0)])

    def _smooth(
        self, track: _Track, bounce: tuple[float, Array] | None, data: BallTrajectoryInput
    ) -> list[BallPosition]:
        """Smooth the path before and after the bounce separately, so the bend stays sharp."""
        measured = dict(zip(track.frames, track.points, strict=True))
        split = np.inf if bounce is None else bounce[0]
        positions: list[BallPosition] = []
        for part in (
            [frame for frame in track.frames if frame <= split],
            [frame for frame in track.frames if frame > split],
        ):
            if not part:
                continue
            frames = range(part[0], part[-1] + 1)
            path = KalmanFilter.smooth([measured.get(frame) for frame in frames], 1 / data.fps)
            positions.extend(
                BallPosition(
                    frame_index=frame,
                    x=float(point[0]) * data.frame_height,
                    y=float(point[1]) * data.frame_height,
                    is_detected=frame in measured,
                )
                for frame, point in zip(frames, path, strict=True)
            )
        return positions

    @staticmethod
    def _to_bounce(bounce: tuple[float, Array] | None, frame_height: int) -> BallBounce | None:
        if bounce is None:
            return None
        exact_frame, position = bounce
        x, y = (position * frame_height).tolist()
        return BallBounce(
            frame_index=round(exact_frame), exact_frame=exact_frame, position=ImagePoint(x=x, y=y)
        )

    @staticmethod
    def _get_point(frame: BallFrame, item: int, frame_height: int) -> Array:
        detection = frame.detections[item]
        return np.array([detection.x, detection.y]) / frame_height

    def _to_track(self, members: list[tuple[BallFrame, int]], frame_height: int) -> _Track:
        return _Track(
            frames=tuple(frame.frame_index for frame, _ in members),
            points=np.array([self._get_point(*member, frame_height) for member in members]),
            sizes=np.array([frame.detections[item].size for frame, item in members]),
            confidence=sum(frame.detections[item].confidence for frame, item in members),
        )
