import asyncio
import json

import httpx
import pytest
from groq import AsyncGroq

from app.clients.groq_llm_client import GroqLlmClient
from app.core.exceptions import ExternalServiceError


def make_client(status: int, body: object, requests: list[httpx.Request]) -> GroqLlmClient:
    """Return a client whose HTTP calls are answered here, without any network."""

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=body)

    sdk = AsyncGroq(
        api_key="fake-key",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    )
    return GroqLlmClient(sdk, model="fake-model", temperature=0.3)


def make_reply(content: str | None) -> dict[str, object]:
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "fake-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
    }


def test_generate_json_when_call_succeeds_returns_reply_and_sends_settings() -> None:
    requests: list[httpx.Request] = []
    client = make_client(200, make_reply('{"a": 1}'), requests)

    assert asyncio.run(client.generate_json("rules", "data")) == '{"a": 1}'

    sent = json.loads(requests[0].content)
    assert sent["model"] == "fake-model"
    assert sent["temperature"] == 0.3
    assert sent["response_format"] == {"type": "json_object"}
    assert [(m["role"], m["content"]) for m in sent["messages"]] == [
        ("system", "rules"),
        ("user", "data"),
    ]


@pytest.mark.parametrize("status", [401, 429, 500])
def test_generate_json_when_api_fails_raises_service_error(status: int) -> None:
    client = make_client(status, {"error": {"message": "no"}}, [])

    with pytest.raises(ExternalServiceError, match="Groq request failed"):
        asyncio.run(client.generate_json("rules", "data"))


def test_generate_json_when_reply_is_empty_raises_service_error() -> None:
    with pytest.raises(ExternalServiceError, match="empty"):
        asyncio.run(make_client(200, make_reply(None), []).generate_json("rules", "data"))
