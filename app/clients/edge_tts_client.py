from collections.abc import Callable, Mapping

from aiohttp import ClientError
from edge_tts import Communicate
from edge_tts.exceptions import EdgeTTSException

from app.core.exceptions import ExternalServiceError
from app.schemas.language import Language


class EdgeTtsClient:
    """Text to speech with the free Microsoft Edge voices. The text is sent to Microsoft."""

    def __init__(
        self,
        voices: Mapping[Language, str],
        communicate: Callable[[str, str], Communicate] = Communicate,
    ) -> None:
        self._voices = voices
        self._communicate = communicate

    async def synthesize(self, text: str, language: Language) -> bytes:
        audio = bytearray()
        try:
            async for chunk in self._communicate(text, self._voices[language]).stream():
                if chunk["type"] == "audio":
                    audio += chunk["data"]
        except (EdgeTTSException, ClientError, TimeoutError, ValueError) as error:
            raise ExternalServiceError(f"Edge text to speech failed: {error}") from error
        if not audio:
            raise ExternalServiceError("Edge text to speech returned no audio")
        return bytes(audio)
