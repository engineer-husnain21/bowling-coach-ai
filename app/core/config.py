from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, read from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    raw_videos_dir: Path = Path("data/raw_videos")
    outputs_dir: Path = Path("outputs")

    capture_fps: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_frame_side: int = Field(default=1280, gt=0)
    max_frame_count: int = Field(default=900, gt=0)
    stabilizer_smoothing_seconds: float = Field(default=0.5, ge=0)

    pose_model_path: Path = Path("weights/yolo11s-pose.pt")
    pose_confidence_threshold: float = Field(default=0.25, ge=0, le=1)
    ball_detector: Literal["motion", "yolo"] = "motion"
    ball_motion_min_difference: int = Field(default=25, gt=0, le=255)
    ball_white_filter: bool = True
    ball_white_max_saturation: int = Field(default=80, ge=0, le=255)
    ball_white_min_brightness: int = Field(default=150, ge=0, le=255)
    ball_model_path: Path = Path("weights/yolo11s.pt")
    ball_class_id: int = Field(default=32, ge=0)
    ball_confidence_threshold: float = Field(default=0.1, ge=0, le=1)
    ball_image_size: int = Field(default=1280, gt=0)

    ball_region_side_meters: float = Field(default=0.5, ge=0)
    ball_region_height_meters: float = Field(default=3.0, gt=0)
    release_position_meters: float = Field(default=1.5, ge=0, lt=20.12)

    min_keypoint_confidence: float = Field(default=0.5, ge=0, le=1)
    keypoint_max_gap_seconds: float = Field(default=0.04, ge=0)
    keypoint_smoothing_window_seconds: float = Field(default=0.12, gt=0)
    keypoint_smoothing_polynomial_order: int = Field(default=2, ge=1, le=5)

    bowler_height_cm: float = Field(default=170, gt=0)
    no_ball_margin_cm: float = Field(default=10, ge=0)

    llm_provider: Literal["groq"] = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = Field(default=0.4, ge=0, le=2)
    groq_api_key: SecretStr | None = None

    tts_voice_english: str = "en-GB-OliverNeural"
    tts_voice_urdu: str = "ur-PK-AsadNeural"


@lru_cache
def get_settings() -> Settings:
    """Return the shared settings instance."""
    return Settings()
