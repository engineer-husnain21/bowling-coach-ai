import json

from pydantic import ValidationError

from app.agents.base_agent import BaseAgent
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.schemas.coach import CoachInput, CoachOutput
from app.schemas.language import Language

SYSTEM_PROMPT = "coach_system"
MAX_ATTEMPTS = 2
MAX_DECIMALS = 2

# The measured speed is an average from release to bounce, so these names would be wrong.
WRONG_SPEED_NAMES = ("release speed", "speed at release", "ریلیز اسپیڈ", "ریلیز کی رفتار")

logger = get_logger(__name__)


class CoachAgent(BaseAgent[CoachInput, CoachOutput]):
    """Turns the measurements of one delivery into coaching feedback."""

    name = "coach"

    async def run(self, data: CoachInput) -> CoachOutput:
        system_prompt = self._prompt_loader.load(SYSTEM_PROMPT)
        user_prompt = self._build_user_prompt(data)
        problem = ""
        for _ in range(MAX_ATTEMPTS):
            reply = await self._llm_client.generate_json(system_prompt, user_prompt)
            try:
                output = CoachOutput.model_validate_json(reply)
            except ValidationError as error:
                problem = f"not the requested JSON ({error.error_count()} problems)"
            else:
                wrong_name = self._find_wrong_speed_name(output)
                if wrong_name is None:
                    return output
                problem = f'calls the average speed "{wrong_name}"'
            logger.warning("Coach reply rejected: %s", problem)
        raise ExternalServiceError(f"The coach gave no usable feedback: {problem}")

    @staticmethod
    def _build_user_prompt(data: CoachInput) -> str:
        """Return the language and the measured values as JSON."""
        metrics = {
            name: round(value, MAX_DECIMALS) if isinstance(value, float) else value
            for name, value in data.metrics.model_dump(mode="json", exclude_none=True).items()
        }
        language = {Language.ENGLISH: "English", Language.URDU: "Urdu"}[data.language]
        return json.dumps({"language": language, "metrics": metrics}, ensure_ascii=False)

    @staticmethod
    def _find_wrong_speed_name(output: CoachOutput) -> str | None:
        text = " ".join(output.model_dump_json().lower().replace("-", " ").split())
        return next((name for name in WRONG_SPEED_NAMES if name in text), None)
