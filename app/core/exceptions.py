class BowlingCoachError(Exception):
    """Base class for every error the application raises on purpose."""


class InvalidInputError(BowlingCoachError):
    """The caller supplied data that cannot be used."""


class NotFoundError(BowlingCoachError):
    """A requested resource does not exist."""


class VideoProcessingError(BowlingCoachError):
    """A video could not be read, cleaned or written."""


class DetectionError(BowlingCoachError):
    """A vision model could not be loaded or run."""


class AnalysisError(BowlingCoachError):
    """A metric could not be computed from the detector output."""


class ExternalServiceError(BowlingCoachError):
    """An outside API such as the LLM or TTS provider failed."""
