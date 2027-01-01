from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings

ENV_EXAMPLE = Path(__file__).parents[3] / ".env.example"


@pytest.fixture(autouse=True)
def clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_settings_when_env_is_empty_uses_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.log_level == "INFO"
    assert settings.outputs_dir == Path("outputs")


def test_settings_when_env_var_is_set_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OUTPUTS_DIR", "elsewhere")

    assert Settings(_env_file=None).outputs_dir == Path("elsewhere")


def test_settings_when_log_level_is_unknown_raises_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "LOUD")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_example_when_compared_to_settings_lists_every_variable() -> None:
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    listed = {line.split("=")[0] for line in lines if line and not line.startswith("#")}

    assert listed == {name.upper() for name in Settings.model_fields}


def test_settings_when_loaded_from_env_example_only_changes_capture_fps_and_key() -> None:
    example = Settings(_env_file=ENV_EXAMPLE)

    assert example.capture_fps == 120
    assert "your-groq-api-key" not in repr(example)
    defaults = {"capture_fps": None, "groq_api_key": None}
    assert example.model_copy(update=defaults) == Settings(_env_file=None)


def test_settings_when_capture_fps_is_empty_trusts_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAPTURE_FPS", "")

    assert Settings(_env_file=None).capture_fps is None
