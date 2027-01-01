"""Write and speak coaching feedback from the reports of one delivery.

Usage: uv run python scripts/run_coach.py --action-report outputs/a_report.json
           --ball-report outputs/b_ball_report.json --language en

Run run_phase1.py (view A) and run_phase3.py (view B) first. One report is enough.
The measurements are sent to the language model provider, and the spoken text to Microsoft.
"""

import argparse
import asyncio
import io
import sys
from collections.abc import Sequence
from pathlib import Path

from groq import AsyncGroq

from app.agents.coach_agent import CoachAgent
from app.clients.edge_tts_client import EdgeTtsClient
from app.clients.groq_llm_client import GroqLlmClient
from app.clients.llm_client import LlmClient
from app.core.config import Settings, get_settings
from app.core.exceptions import BowlingCoachError, InvalidInputError
from app.core.logging import configure_logging, get_logger
from app.core.prompt_loader import PromptLoader
from app.orchestrators.coaching_orchestrator import CoachingOrchestrator
from app.repositories.video_repository import VideoRepository
from app.schemas.ball_analysis import BallAnalysisReport
from app.schemas.bowling_analysis import BowlingAnalysisReport
from app.schemas.coaching import CoachingInput, CoachingReport
from app.schemas.language import Language

logger = get_logger("run_coach")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write and speak coaching feedback.")
    parser.add_argument("--action-report", type=Path, help="report from run_phase1.py (view A)")
    parser.add_argument("--ball-report", type=Path, help="report from run_phase3.py (view B)")
    parser.add_argument(
        "--language",
        type=Language,
        choices=list(Language),
        default=Language.ENGLISH,
        help="feedback language: en or ur (default: en)",
    )
    parser.add_argument("--no-voice", action="store_true", help="write the feedback only")
    parser.add_argument(
        "--output-dir", type=Path, help="where to save results (default: OUTPUTS_DIR)"
    )
    args = parser.parse_args(argv)
    if args.action_report is None and args.ball_report is None:
        parser.error("give --action-report, --ball-report or both")
    return args


def build_llm_client(settings: Settings) -> LlmClient:
    """Return the client for LLM_PROVIDER. Groq is the only provider so far."""
    if settings.groq_api_key is None:
        raise InvalidInputError("Set GROQ_API_KEY in .env to get coach feedback")
    client = AsyncGroq(api_key=settings.groq_api_key.get_secret_value())
    return GroqLlmClient(client, settings.llm_model, settings.llm_temperature)


def build_orchestrator(settings: Settings) -> CoachingOrchestrator:
    voices = {
        Language.ENGLISH: settings.tts_voice_english,
        Language.URDU: settings.tts_voice_urdu,
    }
    return CoachingOrchestrator(
        coach_agent=CoachAgent(build_llm_client(settings), PromptLoader()),
        tts_client=EdgeTtsClient(voices),
    )


async def coach_delivery(
    args: argparse.Namespace, settings: Settings, repository: VideoRepository
) -> CoachingReport:
    action_report = args.action_report and await repository.load_report(
        args.action_report, BowlingAnalysisReport
    )
    ball_report = args.ball_report and await repository.load_report(
        args.ball_report, BallAnalysisReport
    )
    output = await build_orchestrator(settings).run(
        CoachingInput(
            action_report=action_report,
            ball_report=ball_report,
            language=args.language,
            has_voice=not args.no_voice,
        )
    )
    source: Path = args.action_report or args.ball_report
    name = f"{source.stem.removesuffix('_report')}_coach_{args.language}"
    logger.info("Saved %s", await repository.save_report(output.report, name))
    if output.audio is not None:
        logger.info("Saved %s", await repository.save_audio(output.audio, name))
    return output.report


def log_feedback(report: CoachingReport) -> None:
    feedback = report.feedback
    logger.info(feedback.summary)
    for strength in feedback.strengths:
        logger.info("+ %s", strength)
    for improvement in feedback.improvements:
        logger.info("> %s %s", improvement.issue, improvement.drill)
    logger.info(report.accuracy_note)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8")  # Windows consoles cannot print Urdu otherwise.
    settings = get_settings()
    configure_logging(settings.log_level)
    repository = VideoRepository(args.output_dir or settings.outputs_dir)
    try:
        report = asyncio.run(coach_delivery(args, settings, repository))
    except BowlingCoachError as error:
        logger.error("%s", error)
        return 1
    log_feedback(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
