from groq import AsyncGroq, GroqError

from app.core.exceptions import ExternalServiceError


class GroqLlmClient:
    """LLM client for the Groq API."""

    def __init__(self, client: AsyncGroq, model: str, temperature: float) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature

    async def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        try:
            completion = await self._client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        except GroqError as error:
            raise ExternalServiceError(f"Groq request failed: {error}") from error
        content = completion.choices[0].message.content if completion.choices else None
        if not content:
            raise ExternalServiceError("Groq returned an empty reply")
        return content
