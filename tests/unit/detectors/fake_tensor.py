import numpy as np
from numpy.typing import NDArray


class FakeTensor:
    """Stands in for a torch tensor in YOLO results."""

    def __init__(self, values: NDArray[np.float32]) -> None:
        self._values = values

    def __len__(self) -> int:
        return len(self._values)

    def cpu(self) -> NDArray[np.float32]:
        return self._values
