"""Offline router test: patch agent.router.query with a scripted reply."""
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TextBlock:
    def __init__(self, text): self.text = text

class AssistantMessage:
    def __init__(self, content): self.content = content


def fake_query_returning(text):
    async def fake_query(*, prompt, options):
        yield AssistantMessage([TextBlock(text)])
    return fake_query


def main():
    from agent import router

    with patch("agent.router.query", fake_query_returning("tuner")):
        assert router.route("tune wKOZ please") == "tuner"

    with patch("agent.router.query", fake_query_returning("The best is: GEOMETER.")):
        assert router.route("orbital mechanics question") == "geometer"

    with patch("agent.router.query", fake_query_returning("no idea")):
        assert router.route("???") == "tactician"   # fallback

    print("PASS — router offline test")


if __name__ == "__main__":
    main()
