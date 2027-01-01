from pathlib import Path

import pytest

from app.core.exceptions import NotFoundError
from app.core.prompt_loader import PromptLoader


def test_load_when_prompt_exists_returns_its_text(tmp_path: Path) -> None:
    (tmp_path / "coach_system.md").write_text("\nکوچ rules\n\n", encoding="utf-8")

    assert PromptLoader(tmp_path).load("coach_system") == "کوچ rules"


def test_load_when_called_again_does_not_read_the_file_again(tmp_path: Path) -> None:
    path = tmp_path / "coach_system.md"
    path.write_text("first", encoding="utf-8")
    loader = PromptLoader(tmp_path)
    loader.load("coach_system")
    path.write_text("second", encoding="utf-8")

    assert loader.load("coach_system") == "first"


def test_load_when_prompt_is_missing_raises_error(tmp_path: Path) -> None:
    with pytest.raises(NotFoundError, match=r"missing\.md"):
        PromptLoader(tmp_path).load("missing")
