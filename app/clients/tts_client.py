from typing import Protocol

from app.schemas.language import Language


class TtsClient(Protocol):
    """Turns text into speech."""

    async def synthesize(self, text: str, language: Language) -> bytes:
        """Return the spoken text as MP3. Raises ExternalServiceError when the call fails."""
        ...
