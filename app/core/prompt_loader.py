from functools import cache
from pathlib import Path

from app.core.exceptions import NotFoundError

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


class PromptLoader:
    """Reads prompt texts from Markdown files."""

    def __init__(self, prompts_dir: Path = PROMPTS_DIR) -> None:
        self._read = cache(lambda name: self._read_file(prompts_dir / f"{name}.md"))

    def load(self, name: str) -> str:
        """Return the prompt `<name>.md`. Each file is read once."""
        return self._read(name)

    @staticmethod
    def _read_file(path: Path) -> str:
        if not path.is_file():
            raise NotFoundError(f"Prompt not found: {path.name}")
        return path.read_text(encoding="utf-8").strip()
