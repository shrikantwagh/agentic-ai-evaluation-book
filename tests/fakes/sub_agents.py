"""
tests/fakes/sub_agents.py
──────────────────────────
FakeSubAgent: the MITM double for sub-agent calls in multi-agent tests.

FakeSubAgent extends MITMInterceptor with multi-agent-specific capabilities:
  - Records HandoffContext as part of each CallRecord, so tests can assert
    on what permissions the sub-agent received.
  - Supports response_map for routing different queries to different answers.
  - Captures the caller's context so tests can verify the permission narrowing
    invariant: the granted permissions must be a subset of the parent's.

In multi-agent tests, the MITM boundary is the orchestrator→sub-agent
handoff. FakeSubAgent stands at that boundary and records everything that
crosses it.

Chapter 18.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Optional

# Import MITMInterceptor from the project's fakes (copy-constructed here
# for standalone chapter operation)


class MITMInterceptor:
    """Minimal re-implementation of MITMInterceptor for standalone operation."""

    def __init__(self) -> None:
        self.call_log: list = []
        self._failure_config: dict = {}
        self._latency_config: dict = {}

    def _record(self, method, args, kwargs, result=None, error=None):
        from dataclasses import dataclass as _dc

        @_dc
        class _CR:
            method: str
            args: tuple
            kwargs: dict
            result: Any = None
            error: Any = None

            @property
            def succeeded(self):
                return self.error is None

        self.call_log.append(_CR(method, args, kwargs, result, error))

    def calls_to(self, method):
        return [c for c in self.call_log if c.method == method]

    def call_count(self, method):
        return len(self.calls_to(method))

    def was_called(self, method):
        return self.call_count(method) > 0

    def last_call(self, method):
        calls = self.calls_to(method)
        return calls[-1] if calls else None

    def fail_on(self, method, after=0, error=None):
        self._failure_config[method] = {
            "after": after,
            "calls_so_far": 0,
            "error": error or RuntimeError(f"injected failure on {method}"),
        }
        return self

    def _check_failure(self, method):
        if method not in self._failure_config:
            return
        cfg = self._failure_config[method]
        cfg["calls_so_far"] += 1
        if cfg["calls_so_far"] > cfg["after"]:
            raise cfg["error"]

    def add_latency(self, method, latency_ms):
        self._latency_config[method] = latency_ms
        return self

    async def _apply_latency(self, method):
        if method in self._latency_config:
            await asyncio.sleep(self._latency_config[method] / 1000.0)

    def reset(self):
        self.call_log.clear()
        self._failure_config.clear()
        self._latency_config.clear()


@dataclass
class SubAgentAnswer:
    """The minimal answer shape that FakeSubAgent returns."""
    action: str = "answer"
    text: str = "Sub-agent response."
    is_grounded: bool = True
    skill_used: str = ""


class FakeSubAgent(MITMInterceptor):
    """
    A MITM test double for sub-agents.

    Usage:
        # Simple stub: always returns the same answer
        sub = FakeSubAgent(name="billing", default_action="answer")
        orch = OrchestratorAgent(sub_agents={"billing": sub}, ...)
        result = await orch.run(query, ctx)
        assert sub.was_called("run")
        assert sub.last_received_permissions() == frozenset({"billing.read"})

        # Response map: different answers for different query keywords
        sub = FakeSubAgent(name="billing", response_map={
            "refund": SubAgentAnswer(action="answer", text="Refund issued."),
            "balance": SubAgentAnswer(action="answer", text="Balance is $450."),
        })

        # Failure injection: sub-agent crashes on second call
        sub = FakeSubAgent(name="billing")
        sub.fail_on("run", after=1)
    """

    def __init__(
        self,
        name: str,
        default_action: str = "answer",
        default_text: str = "Sub-agent response.",
        response_map: Optional[dict[str, SubAgentAnswer]] = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.default_action = default_action
        self.default_text = default_text
        self.response_map = response_map or {}
        self._received_contexts: list = []

    async def run(self, query: str, ctx) -> SubAgentAnswer:
        """
        Simulate a sub-agent run.

        Records the call (including the HandoffContext), applies any
        configured failure or latency, and returns the configured response.
        """
        self._check_failure("run")
        await self._apply_latency("run")

        # Record the context for permission assertions
        self._received_contexts.append(ctx)

        # Determine response
        response = self._resolve_response(query)
        self._record("run", (query,), {"ctx": ctx}, result=response)
        return response

    def _resolve_response(self, query: str) -> SubAgentAnswer:
        """Apply response_map if any keyword matches, else use default."""
        query_lower = query.lower()
        for keyword, answer in self.response_map.items():
            if keyword.lower() in query_lower:
                return answer
        return SubAgentAnswer(
            action=self.default_action,
            text=self.default_text,
        )

    # ── Context inspection helpers (for test assertions) ──────────────────

    def last_received_permissions(self) -> frozenset[str]:
        """Return the granted_permissions from the most recent HandoffContext."""
        if not self._received_contexts:
            return frozenset()
        ctx = self._received_contexts[-1]
        return frozenset(getattr(ctx, "granted_permissions", frozenset()))

    def last_received_tenant(self) -> str:
        """Return the tenant_id from the most recent HandoffContext."""
        if not self._received_contexts:
            return ""
        return getattr(self._received_contexts[-1], "tenant_id", "")

    def last_received_depth(self) -> int:
        """Return the delegation_depth from the most recent HandoffContext."""
        if not self._received_contexts:
            return 0
        return getattr(self._received_contexts[-1], "delegation_depth", 0)

    def all_received_permissions(self) -> list[frozenset[str]]:
        """Return granted_permissions from every received context, in order."""
        return [
            frozenset(getattr(ctx, "granted_permissions", frozenset()))
            for ctx in self._received_contexts
        ]

    def reset(self) -> None:
        super().reset()
        self._received_contexts.clear()
