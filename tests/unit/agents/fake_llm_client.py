class FakeLlmClient:
    """Returns the given replies in order and records the prompts."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = iter(replies)
        self.prompts: list[tuple[str, str]] = []

    async def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append((system_prompt, user_prompt))
        return next(self._replies)
