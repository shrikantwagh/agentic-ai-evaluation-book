# Author: Shrikant Wagh
# rag_app/generation/llm.py
# Introduced: Chapter 7 (Generation Contract testing)
# Stub present here so the package imports cleanly from Chapter 1.

from __future__ import annotations


class LLMWrapper:
    """
    Production LLM wrapper. Stub for Chapters 1-6; full in Chapter 7.

    Chapter 7 adds: real API client, retry logic, token counting,
    and the groundedness evaluation framework.
    """

    def __init__(self, model: str = "claude-sonnet-4-6", **kwargs) -> None:
        self.model = model

    def generate(self, prompt: str) -> str:
        raise NotImplementedError(
            "LLMWrapper requires a real API key. "
            "Use FakeLLM in tests (Chapter 3) or configure an API client."
        )
