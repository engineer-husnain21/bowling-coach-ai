from abc import ABC, abstractmethod

from app.schemas.video import Video


class BasePreprocessor[TInput](ABC):
    """One step that reads or cleans a video before detection."""

    @abstractmethod
    def process(self, source: TInput) -> Video: ...
