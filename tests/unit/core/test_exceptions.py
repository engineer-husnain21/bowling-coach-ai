import pytest

from app.core.exceptions import (
    AnalysisError,
    BowlingCoachError,
    DetectionError,
    ExternalServiceError,
    InvalidInputError,
    NotFoundError,
    VideoProcessingError,
)


@pytest.mark.parametrize(
    "error_type",
    [
        AnalysisError,
        DetectionError,
        ExternalServiceError,
        InvalidInputError,
        NotFoundError,
        VideoProcessingError,
    ],
)
def test_error_when_raised_is_caught_as_base_error(error_type: type[BowlingCoachError]) -> None:
    with pytest.raises(BowlingCoachError, match="reason"):
        raise error_type("reason")
