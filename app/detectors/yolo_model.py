from pathlib import Path
from typing import Any


def load_yolo_model(weights_path: Path) -> Any:  # noqa: ANN401
    """Load YOLO weights. Official weights are downloaded when the file is missing."""
    from ultralytics import YOLO  # Imported here because it is slow to load.

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights_path))
