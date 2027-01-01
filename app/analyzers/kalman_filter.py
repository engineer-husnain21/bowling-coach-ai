import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

# All lengths are fractions of the frame height, so the filter suits any video size.
MEASUREMENT_ERROR = 0.002

# While following the ball, allow the sudden turn of a bounce. Smoothing works on a path that is
# already split at the bounce, so it can assume gentle changes.
TRACKING_ACCELERATION = 15.0
SMOOTHING_ACCELERATION = 3.0


class KalmanFilter:
    """Constant-velocity Kalman filter for one point in an image.

    `state` holds position and velocity as rows, x and y as columns. Both axes share `covariance`.
    Changes of speed are treated as random acceleration.
    """

    def __init__(
        self,
        first: Array,
        second: Array,
        seconds: float,
        acceleration: float = TRACKING_ACCELERATION,
    ) -> None:
        """Start from two positions measured `seconds` apart."""
        self._acceleration = acceleration
        variance = MEASUREMENT_ERROR**2
        self.state: Array = np.array([second, (second - first) / seconds])
        self.covariance: Array = variance * np.array(
            [[1, 1 / seconds], [1 / seconds, 2 / seconds**2]]
        )

    def predict(self, seconds: float) -> None:
        move = self._get_move(seconds)
        self.state = move @ self.state
        self.covariance = move @ self.covariance @ move.T + self._get_noise(
            seconds, self._acceleration
        )

    def update(self, position: Array) -> None:
        gain = self.covariance[:, 0] / (self.covariance[0, 0] + MEASUREMENT_ERROR**2)
        self.state = self.state + np.outer(gain, position - self.state[0])
        self.covariance = self.covariance - np.outer(gain, self.covariance[0])

    def get_position_error(self) -> float:
        """Return the expected distance, per axis, between the prediction and a measurement."""
        return float(np.sqrt(self.covariance[0, 0] + MEASUREMENT_ERROR**2))

    @classmethod
    def smooth(cls, measured: list[Array | None], seconds: float) -> Array:
        """Return the best position in every frame, using the measurements before and after it.

        Frames are `seconds` apart. The first and last must be measured.
        """
        known = [index for index, position in enumerate(measured) if position is not None]
        points = [position for position in measured if position is not None]
        if len(points) < 2:
            return np.array(points)
        # A wide starting covariance lets the data decide the first velocity.
        current = cls(points[0], points[1], seconds * (known[1] - known[0]), SMOOTHING_ACCELERATION)
        current.state[0] = points[0]
        current.covariance = np.diag([MEASUREMENT_ERROR**2, 1.0])
        states, covariances = [current.state], [current.covariance]
        for position in measured[1:]:
            current.predict(seconds)
            if position is not None:
                current.update(position)
            states.append(current.state)
            covariances.append(current.covariance)

        move, noise = cls._get_move(seconds), cls._get_noise(seconds, SMOOTHING_ACCELERATION)
        smoothed = states[-1]
        positions = [smoothed[0]]
        for state, covariance in zip(states[-2::-1], covariances[-2::-1], strict=True):
            gain = covariance @ move.T @ np.linalg.inv(move @ covariance @ move.T + noise)
            smoothed = state + gain @ (smoothed - move @ state)
            positions.append(smoothed[0])
        return np.array(positions[::-1])

    @staticmethod
    def _get_move(seconds: float) -> Array:
        return np.array([[1.0, seconds], [0.0, 1.0]])

    @staticmethod
    def _get_noise(seconds: float, acceleration: float) -> Array:
        effect = np.array([seconds**2 / 2, seconds])
        return acceleration**2 * np.outer(effect, effect)
