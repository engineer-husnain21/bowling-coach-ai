import asyncio
from collections.abc import AsyncIterator

import pytest
from edge_tts.exceptions import NoAudioReceived

from app.clients.edge_tts_client import EdgeTtsClient
from app.core.exceptions import ExternalServiceError
from app.schemas.language import Language

VOICES = {Language.ENGLISH: "english-voice", Language.URDU: "urdu-voice"}


class FakeCommunicate:
    def __init__(self, chunks: list[dict[str, object]], error: Exception | None = None) -> None:
        self._chunks = chunks
        self._error = error

    async def stream(self) -> AsyncIterator[dict[str, object]]:
        for chunk in self._chunks:
            yield chunk
        if self._error is not None:
            raise self._error


def synthesize(
    communicate: FakeCommunicate, language: Language = Language.ENGLISH
) -> tuple[bytes, list[tuple[str, str]]]:
    """Return the audio and the text and voice of each request."""
    requests: list[tuple[str, str]] = []

    def create(text: str, voice: str) -> FakeCommunicate:
        requests.append((text, voice))
        return communicate

    client = EdgeTtsClient(VOICES, create)
    return asyncio.run(client.synthesize("hello", language)), requests


@pytest.mark.parametrize(
    ("language", "voice"), [(Language.ENGLISH, "english-voice"), (Language.URDU, "urdu-voice")]
)
def test_synthesize_when_language_changes_uses_its_voice(language: Language, voice: str) -> None:
    chunks: list[dict[str, object]] = [
        {"type": "audio", "data": b"ab"},
        {"type": "SentenceBoundary", "text": "hello"},
        {"type": "audio", "data": b"cd"},
    ]

    audio, requests = synthesize(FakeCommunicate(chunks), language)

    assert audio == b"abcd"
    assert requests == [("hello", voice)]


@pytest.mark.parametrize("error", [NoAudioReceived("none"), TimeoutError("slow")])
def test_synthesize_when_service_fails_raises_service_error(error: Exception) -> None:
    with pytest.raises(ExternalServiceError, match="Edge text to speech failed"):
        synthesize(FakeCommunicate([], error))


def test_synthesize_when_no_audio_arrives_raises_service_error() -> None:
    with pytest.raises(ExternalServiceError, match="no audio"):
        synthesize(FakeCommunicate([]))
