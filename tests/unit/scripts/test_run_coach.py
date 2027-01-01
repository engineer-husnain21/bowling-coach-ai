import asyncio
import json
from pathlib import Path

import pytest

from app.agents.coach_agent import CoachAgent
from app.core.config import Settings
from app.core.exceptions import InvalidInputError
from app.core.prompt_loader import PromptLoader
from app.orchestrators.coaching_orchestrator import CoachingOrchestrator
from app.repositories.video_repository import VideoRepository
from app.schemas.coaching import CoachingReport
from app.schemas.language import Language
from scripts.run_coach import build_llm_client, main
from tests.unit.agents.fake_llm_client import FakeLlmClient
from tests.unit.report_factories import make_action_report, make_ball_report

REPLY = json.dumps(
    {
        "summary": "اچھی گیند",
        "strengths": ["لمبائی اچھی تھی"],
        "improvements": [{"issue": "رن اپ", "drill": "قدم گنیں"}],
        "spoken_feedback": "بہت اچھے",
    }
)


class FakeTtsClient:
    async def synthesize(self, text: str, language: Language) -> bytes:
        return b"mp3"


@pytest.fixture
def reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Save both reports, and replace the language model and the voice with fakes."""
    repository = VideoRepository(tmp_path)
    action = asyncio.run(repository.save_report(make_action_report(), "clip_report"))
    ball = asyncio.run(repository.save_report(make_ball_report(), "clip_ball_report"))
    agent = CoachAgent(FakeLlmClient([REPLY]), PromptLoader())
    monkeypatch.setattr(
        "scripts.run_coach.build_orchestrator",
        lambda _: CoachingOrchestrator(agent, FakeTtsClient()),
    )
    return str(action), str(ball)


def test_main_when_both_reports_are_given_saves_feedback_and_audio(
    tmp_path: Path, reports: tuple[str, str]
) -> None:
    action, ball = reports
    options = ["--language", "ur", "--output-dir", str(tmp_path)]

    assert main(["--action-report", action, "--ball-report", ball, *options]) == 0

    saved = (tmp_path / "clip_coach_ur.json").read_text(encoding="utf-8")
    report = CoachingReport.model_validate_json(saved)
    assert "اچھی گیند" in saved
    assert report.metrics.average_speed_release_to_bounce_kmh == 99
    assert report.metrics.elbow_extension_degrees == 8
    assert (tmp_path / "clip_coach_ur.mp3").read_bytes() == b"mp3"


def test_main_when_voice_is_off_saves_no_audio(tmp_path: Path, reports: tuple[str, str]) -> None:
    options = ["--no-voice", "--output-dir", str(tmp_path)]

    assert main(["--ball-report", reports[1], *options]) == 0

    assert (tmp_path / "clip_ball_coach_en.json").is_file()
    assert not list(tmp_path.glob("*.mp3"))


def test_main_when_report_is_missing_returns_error_code(tmp_path: Path) -> None:
    assert main(["--ball-report", str(tmp_path / "missing.json")]) == 1


def test_main_when_no_report_is_given_exits_with_usage_error() -> None:
    with pytest.raises(SystemExit):
        main([])


def test_build_llm_client_when_key_is_missing_explains_what_to_do() -> None:
    with pytest.raises(InvalidInputError, match="GROQ_API_KEY"):
        build_llm_client(Settings(_env_file=None, groq_api_key=None))
