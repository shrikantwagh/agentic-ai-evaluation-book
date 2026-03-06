# Author: Shrikant Wagh
# rag_app/agent/loop.py
"""
AgentLoop — bounded execution loop for the agent.

Enforces the Agent Contract: the agent terminates within a fixed number
of steps. Divergent loops are a production failure mode; this is the
technical control against them.

MAX_ITERATIONS is intentionally low (default 10). If the agent hasn't
resolved the request in 10 skill/tool invocations, something is wrong
and the request should escalate to a human.
"""

from __future__ import annotations

from rag_app.core.models import Answer, RequestContext

MAX_ITERATIONS = 10


class LoopExceededError(Exception):
    """Raised when the agent exceeds MAX_ITERATIONS without resolving."""


class AgentLoop:
    """
    Wraps the agent's main execution step and enforces termination.

    Usage:
        loop = AgentLoop(max_iterations=10)
        for iteration in loop:
            result = await execute_step(...)
            if result.is_terminal:
                break
    """

    def __init__(self, max_iterations: int = MAX_ITERATIONS) -> None:
        self.max_iterations = max_iterations
        self._iteration = 0

    def __iter__(self):
        return self

    def __next__(self) -> int:
        if self._iteration >= self.max_iterations:
            raise LoopExceededError(
                f"Agent exceeded maximum iterations ({self.max_iterations}). "
                "This request is being escalated. Check for routing loops."
            )
        self._iteration += 1
        return self._iteration

    @property
    def iteration(self) -> int:
        return self._iteration
