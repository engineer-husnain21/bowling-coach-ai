import asyncio
import json

import pytest

from app.agents.coach_agent import CoachAgent
from app.core.exceptions import ExternalServiceError
from app.core.prompt_loader import PromptLoader
from app.schemas.coach import CoachInput, CoachMetrics, CoachOutput
from app.schemas.language import Language
from app.schemas.no_ball import NoBallVerdict
from app.schemas.pitch_map import BallLength
from app.schemas.pose_frame import BowlingArm
from tests.unit.agents.fake_llm_client import FakeLlmClient

METRICS = CoachMetrics(
    bowling_arm=BowlingArm.RIGHT,
    elbow_extension_degrees=8.123456,
    elbow_extension_limit_degrees=15,
    front_foot_check=NoBallVerdict.TOO_CLOSE_TO_CALL,
    average_speed_release_to_bounce_kmh=98.76543,
    ball_length=BallLength.GOOD,
)


def make_reply(spoken: str = "Good ball. Keep your run-up even.") -> str:
    return json.dumps(
        {
            "summary": "A good length ball.",
            "strengths": ["Good length."],
            "improvements": [{"issue": "Land earlier.", "drill": "Mark your run-up."}],
            "spoken_feedback": spoken,
        },
        ensure_ascii=False,
    )


def run(replies: list[str], language: Language = Language.ENGLISH) -> tuple[CoachOutput, list[str]]:
    """Return the feedback and the user prompts that were sent."""
    client = FakeLlmClient(replies)
    agent = CoachAgent(client, PromptLoader())
    output = asyncio.run(agent.run(CoachInput(metrics=METRICS, language=language)))
    assert all(system == PromptLoader().load("coach_system") for system, _ in client.prompts)
    return output, [user for _, user in client.prompts]


def test_run_when_reply_is_valid_returns_feedback() -> None:
    output, prompts = run([make_reply()])

    assert output.summary == "A good length ball."
    assert output.improvements[0].drill == "Mark your run-up."
    assert len(prompts) == 1


def test_run_when_called_sends_only_measured_values_with_units() -> None:
    _, prompts = run([make_reply()])

    assert json.loads(prompts[0]) == {
        "language": "English",
        "metrics": {
            "bowling_arm": "right",
            "elbow_extension_degrees": 8.12,
            "elbow_extension_limit_degrees": 15,
            "front_foot_check": "too_close_to_call",
            "average_speed_release_to_bounce_kmh": 98.77,
            "ball_length": "good",
        },
    }


def test_run_when_language_is_urdu_asks_for_it_and_keeps_urdu_text() -> None:
    output, prompts = run([make_reply("اچھی گیند تھی۔")], Language.URDU)

    assert json.loads(prompts[0])["language"] == "Urdu"
    assert output.spoken_feedback == "اچھی گیند تھی۔"


@pytest.mark.parametrize(
    "bad_reply",
    [
        "Sure! Here is your feedback.",
        "{}",
        make_reply("Your release speed was 99."),
        make_reply("Your Release-Speed was 99."),
        make_reply("آپ کی ریلیز کی رفتار اچھی تھی۔"),
    ],
    ids=["no json", "missing fields", "wrong speed name", "hyphen", "urdu speed name"],
)
def test_run_when_first_reply_is_unusable_tries_once_more(bad_reply: str) -> None:
    output, prompts = run([bad_reply, make_reply()])

    assert output.summary == "A good length ball."
    assert len(prompts) == 2


def test_run_when_replies_stay_unusable_raises_error() -> None:
    with pytest.raises(ExternalServiceError, match="no usable feedback"):
        run(["{}", make_reply("Nice release speed."), make_reply()])


def test_run_when_correct_speed_name_is_used_accepts_it() -> None:
    text = "Your average speed from release to bounce was about 99 kilometers per hour."

    output, _ = run([make_reply(text)])

    assert output.spoken_feedback == text
