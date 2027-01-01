from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, read from environment variables and `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    raw_videos_dir: Path = Path("data/raw_videos")
    outputs_dir: Path = Path("outputs")


@lru_cache
def get_settings() -> Settings:
    """Return the shared settings instance."""
    return Settings()
