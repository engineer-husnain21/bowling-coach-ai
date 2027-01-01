from app.agents.base_agent import BaseAgent
from app.clients.tts_client import TtsClient
from app.core.exceptions import AnalysisError, ExternalServiceError, InvalidInputError
from app.core.logging import get_logger
from app.schemas.ball_analysis import BallAnalysisReport
from app.schemas.bowling_analysis import BowlingAnalysisReport
from app.schemas.coach import CoachInput, CoachMetrics, CoachOutput
from app.schemas.coaching import ACCURACY_NOTES, CoachingInput, CoachingOutput, CoachingReport

logger = get_logger(__name__)


class CoachingOrchestrator:
    """Runs the last steps: combine the metrics of both views, write feedback, speak it."""

    def __init__(
        self, coach_agent: BaseAgent[CoachInput, CoachOutput], tts_client: TtsClient
    ) -> None:
        self._coach_agent = coach_agent
        self._tts_client = tts_client

    async def run(self, data: CoachingInput) -> CoachingOutput:
        metrics = self._combine_metrics(data.action_report, data.ball_report)
        logger.info("Writing feedback")
        feedback = await self._coach_agent.run(CoachInput(metrics=metrics, language=data.language))
        report = CoachingReport(
            language=data.language,
            metrics=metrics,
            feedback=feedback,
            accuracy_note=ACCURACY_NOTES[data.language],
        )
        audio = await self._speak(report) if data.has_voice else None
        return CoachingOutput(report=report, audio=audio)

    async def _speak(self, report: CoachingReport) -> bytes | None:
        """Return the audio, or None when it fails, because the written feedback is still useful."""
        logger.info("Creating voice")
        text = f"{report.feedback.spoken_feedback}\n{report.accuracy_note}"
        try:
            return await self._tts_client.synthesize(text, report.language)
        except ExternalServiceError as error:
            logger.warning("No voice was created: %s", error)
            return None

    def _combine_metrics(
        self, action: BowlingAnalysisReport | None, ball: BallAnalysisReport | None
    ) -> CoachMetrics:
        arms = {report.arm for report in (action, ball) if report is not None}
        if not arms:
            raise InvalidInputError("Give a view A report, a view B report or both")
        if len(arms) > 1:
            raise InvalidInputError("The two reports are for different bowling arms")
        values = {
            **(self._get_action_values(action) if action else {}),
            **(self._get_ball_values(ball) if ball else {}),
        }
        metrics = CoachMetrics(bowling_arm=arms.pop(), **values)
        if not metrics.has_measurement():
            raise AnalysisError("Nothing was measured in this delivery, so there is no feedback")
        return metrics

    @staticmethod
    def _get_action_values(report: BowlingAnalysisReport) -> dict[str, object]:
        elbow = report.arm_action.extension_check
        landing = report.run_up.front_foot_landing
        no_ball = report.no_ball
        return {
            "elbow_extension_degrees": elbow and elbow.extension_degrees,
            "elbow_extension_limit_degrees": elbow and elbow.limit_degrees,
            "run_up_steps_per_second": report.run_up.steps_per_second,
            "run_up_step_time_variation_percent": report.run_up.step_time_variation_percent,
            "front_foot_landing_seconds_before_release": landing and landing.seconds_before_release,
            "front_foot_check": no_ball and no_ball.verdict,
            "ankle_past_popping_crease_cm": no_ball and no_ball.ankle_past_crease_cm,
        }

    @staticmethod
    def _get_ball_values(report: BallAnalysisReport) -> dict[str, object]:
        """An implausible speed is a measuring error, so the coach never sees it."""
        speed, pitch_map = report.speed, report.pitch_map
        return {
            "batter_hand": pitch_map.batter_hand,
            "average_speed_release_to_bounce_kmh": (
                speed.average_speed_kmh if speed.is_plausible else None
            ),
            "ball_length": pitch_map.length,
            "ball_line": pitch_map.line,
            "bounce_meters_from_batter_stumps": pitch_map.meters_from_batter_stumps,
        }
