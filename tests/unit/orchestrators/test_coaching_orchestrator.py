import asyncio

import pytest

from app.agents.base_agent import BaseAgent
from app.core.exceptions import AnalysisError, ExternalServiceError, InvalidInputError
from app.core.prompt_loader import PromptLoader
from app.orchestrators.coaching_orchestrator import CoachingOrchestrator
from app.schemas.ball_analysis import BallAnalysisReport
from app.schemas.bowling_analysis import BowlingAnalysisReport
from app.schemas.coach import CoachImprovement, CoachInput, CoachMetrics, CoachOutput
from app.schemas.coaching import CoachingInput, CoachingOutput
from app.schemas.language import Language
from app.schemas.no_ball import NoBallVerdict
from app.schemas.pitch_map import BallLength, BallLine, BatterHand
from app.schemas.pose_frame import BowlingArm
from tests.unit.agents.fake_llm_client import FakeLlmClient
from tests.unit.report_factories import make_action_report, make_ball_report


class FakeCoachAgent(BaseAgent[CoachInput, CoachOutput]):
    name = "fake"

    def __init__(self) -> None:
        super().__init__(FakeLlmClient([]), PromptLoader())
        self.inputs: list[CoachInput] = []

    async def run(self, data: CoachInput) -> CoachOutput:
        self.inputs.append(data)
        return CoachOutput(
            summary="Good.",
            strengths=[],
            improvements=[CoachImprovement(issue="Rhythm.", drill="Count steps.")],
            spoken_feedback="Well bowled.",
        )


class FakeTtsClient:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error
        self.requests: list[tuple[str, Language]] = []

    async def synthesize(self, text: str, language: Language) -> bytes:
        self.requests.append((text, language))
        if self._error is not None:
            raise self._error
        return b"mp3"


def run(
    action: BowlingAnalysisReport | None,
    ball: BallAnalysisReport | None,
    tts: FakeTtsClient | None = None,
    language: Language = Language.ENGLISH,
    has_voice: bool = True,
) -> tuple[CoachingOutput, FakeCoachAgent]:
    agent = FakeCoachAgent()
    data = CoachingInput(
        action_report=action, ball_report=ball, language=language, has_voice=has_voice
    )
    return asyncio.run(CoachingOrchestrator(agent, tts or FakeTtsClient()).run(data)), agent


def test_run_when_both_views_were_measured_combines_their_metrics() -> None:
    output, agent = run(make_action_report(), make_ball_report())

    assert agent.inputs[0].metrics == CoachMetrics(
        bowling_arm=BowlingArm.RIGHT,
        batter_hand=BatterHand.RIGHT,
        elbow_extension_degrees=8,
        elbow_extension_limit_degrees=15,
        run_up_steps_per_second=4,
        run_up_step_time_variation_percent=6,
        front_foot_landing_seconds_before_release=0.1,
        front_foot_check=NoBallVerdict.LEGAL,
        ankle_past_popping_crease_cm=-20,
        average_speed_release_to_bounce_kmh=99,
        ball_length=BallLength.GOOD,
        ball_line=BallLine.OUTSIDE_OFF,
        bounce_meters_from_batter_stumps=6.6,
    )
    assert output.audio == b"mp3"


def test_run_when_only_one_view_was_measured_leaves_the_rest_out() -> None:
    _, agent = run(None, make_ball_report())

    metrics = agent.inputs[0].metrics
    assert metrics.average_speed_release_to_bounce_kmh == 99
    assert metrics.elbow_extension_degrees is None


def test_run_when_speed_is_implausible_hides_it_from_the_coach() -> None:
    _, agent = run(None, make_ball_report(speed_kmh=450, is_plausible=False))

    assert agent.inputs[0].metrics.average_speed_release_to_bounce_kmh is None
    assert agent.inputs[0].metrics.ball_length is BallLength.GOOD


@pytest.mark.parametrize(
    ("language", "phrase"),
    [(Language.ENGLISH, "not an official ICC"), (Language.URDU, "آئی سی سی")],
)
def test_run_when_feedback_is_spoken_always_adds_accuracy_note(
    language: Language, phrase: str
) -> None:
    tts = FakeTtsClient()

    output, _ = run(make_action_report(), None, tts, language)

    text, spoken_language = tts.requests[0]
    assert text.startswith("Well bowled.")
    assert phrase in text
    assert phrase in output.report.accuracy_note
    assert spoken_language is language


def test_run_when_voice_fails_still_returns_feedback() -> None:
    output, _ = run(make_action_report(), None, FakeTtsClient(ExternalServiceError("offline")))

    assert output.audio is None
    assert output.report.feedback.summary == "Good."


def test_run_when_voice_is_turned_off_does_not_call_it() -> None:
    tts = FakeTtsClient()

    output, _ = run(make_action_report(), None, tts, has_voice=False)

    assert output.audio is None
    assert tts.requests == []


def test_run_when_nothing_was_measured_raises_error() -> None:
    with pytest.raises(AnalysisError, match="Nothing was measured"):
        run(make_action_report(is_measured=False), None)


def test_run_when_reports_do_not_fit_raises_error() -> None:
    with pytest.raises(InvalidInputError, match="view A report"):
        run(None, None)
    with pytest.raises(InvalidInputError, match="different bowling arms"):
        run(make_action_report(arm=BowlingArm.LEFT), make_ball_report())
