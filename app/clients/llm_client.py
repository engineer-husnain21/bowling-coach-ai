from typing import Protocol


class LlmClient(Protocol):
    """Talks to a large language model."""

    async def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's reply, which is asked to be one JSON object.

        The system prompt must describe the JSON. Raises ExternalServiceError when the call fails.
        """
        ...
