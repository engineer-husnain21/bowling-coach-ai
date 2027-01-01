from abc import ABC, abstractmethod

from pydantic import BaseModel


class BaseAnalyzer[TInput: BaseModel, TOutput: BaseModel](ABC):
    """Computes one metric. Pure: the same input always gives the same output."""

    @abstractmethod
    def analyze(self, data: TInput) -> TOutput: ...
