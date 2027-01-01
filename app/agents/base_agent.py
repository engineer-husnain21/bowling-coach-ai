from abc import ABC, abstractmethod

from pydantic import BaseModel

from app.clients.llm_client import LlmClient
from app.core.prompt_loader import PromptLoader


class BaseAgent[TInput: BaseModel, TOutput: BaseModel](ABC):
    """One focused AI task."""

    name: str

    def __init__(self, llm_client: LlmClient, prompt_loader: PromptLoader) -> None:
        self._llm_client = llm_client
        self._prompt_loader = prompt_loader

    @abstractmethod
    async def run(self, data: TInput) -> TOutput: ...
