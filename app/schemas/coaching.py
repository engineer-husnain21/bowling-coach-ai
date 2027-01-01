from pydantic import BaseModel

from app.schemas.ball_analysis import BallAnalysisReport
from app.schemas.bowling_analysis import BowlingAnalysisReport
from app.schemas.coach import CoachMetrics, CoachOutput
from app.schemas.language import Language

# Added to every feedback by code, so it does not depend on the language model.
ACCURACY_NOTES = {
    Language.ENGLISH: (
        "All values are estimates from phone video. The elbow angle is not an official ICC "
        "verdict, and the front foot check is not an umpiring decision."
    ),
    Language.URDU: (
        "یہ تمام اندازے فون کی ویڈیو سے لگائے گئے ہیں۔ "
        "کہنی کا زاویہ آئی سی سی کا سرکاری فیصلہ نہیں ہے، "
        "اور اگلے پاؤں کی جانچ امپائر کا فیصلہ نہیں ہے۔"
    ),
}


class CoachingInput(BaseModel):
    """Reports of the same delivery. Either view may be missing."""

    action_report: BowlingAnalysisReport | None = None
    ball_report: BallAnalysisReport | None = None
    language: Language
    has_voice: bool = True


class CoachingReport(BaseModel):
    language: Language
    metrics: CoachMetrics
    feedback: CoachOutput
    accuracy_note: str


class CoachingOutput(BaseModel):
    """Feedback, and its MP3 audio unless the voice was turned off or failed."""

    report: CoachingReport
    audio: bytes | None = None
