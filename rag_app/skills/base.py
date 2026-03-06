"""
rag_app/skills/base.py
───────────────────────
SkillBase: the interface every skill must satisfy, and supporting types.

A skill is the agent's domain-specific action unit. It receives a query,
a request context, and the chunks the retriever returned; it produces an
Answer and a list of tool calls.

Why skills are independently testable
──────────────────────────────────────
The Skill Contract (Chapter 2, Section 2.7) requires that skills be
testable without the full agent loop. This is not a test convenience — it
is an architectural constraint that produces a better system.

When skills are independently testable:
  - A regression in the refund skill shows up as a failing refund-skill
    test, not as a degradation in a general agent accuracy metric that
    could be caused by any of five components.
  - A new developer can understand a skill's contract by reading its
    tests, without reading the full agent loop.
  - Skills can be versioned and compared (SK-4) without running the
    entire agent pipeline.

The SkillBase interface enforces this by requiring every skill to implement
`run(query, ctx, chunks)` — the same three inputs the agent would pass.
Skills must not call the retriever, must not call the agent, and must not
modify global state outside of their declared tool calls.

Skill vs. the agent loop
─────────────────────────
The agent loop (in rag_app/agent.py) handles: query parsing, skill
routing, retrieval, and assembling the final response. Skills handle:
the domain-specific decision of what to do with the retrieved evidence.

The boundary is retrieval: the agent retrieves, the skill generates.
Skills are given chunks; they must not fetch more.

Chapter 8, Section 8.2.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from rag_app.core.models import Answer, Chunk, RequestContext


# ══════════════════════════════════════════════════════════════════════════════
# SkillInput — structured input to a skill
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class SkillInput:
    """
    Structured input to a skill's run() method.

    Separating SkillInput from the three positional arguments (query, ctx,
    chunks) makes it easier to construct test cases, log inputs for
    debugging, and extend the input schema without changing every call site.

    Fields:
        query:   The user's natural language query.
        ctx:     The request context (auth, tenant, permissions).
        chunks:  ACL-filtered, threshold-filtered retrieved chunks.
        metadata: Additional key-value context (e.g., session history,
                  detected entities from upstream parsing).
    """
    query: str
    ctx: RequestContext
    chunks: list[Chunk]
    metadata: dict = field(default_factory=dict)


# ══════════════════════════════════════════════════════════════════════════════
# SkillResult — structured output from a skill
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class SkillResult:
    """
    Structured output from a skill's run() method.

    The agent's loop assembles the final Answer from SkillResult. Tests
    can assert directly on SkillResult without assembling the full Answer.

    Fields:
        answer:         The Answer this skill produced.
        skill_name:     Name of the skill that produced this result.
        tool_calls:     Tool calls the skill decided to make.
        validation_errors: Any AnswerValidator violations detected.
    """
    answer: Answer
    skill_name: str
    tool_calls: list[dict] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.validation_errors) == 0


# ══════════════════════════════════════════════════════════════════════════════
# SkillBase — the protocol every skill must implement
# ══════════════════════════════════════════════════════════════════════════════


@runtime_checkable
class SkillProtocol(Protocol):
    """The minimal interface the agent and tests expect from any skill."""

    name: str
    version: str
    TOOL_PERMISSIONS: frozenset[str]

    async def run(
        self, query: str, ctx: RequestContext, chunks: list[Chunk]
    ) -> Answer: ...

    def can_handle(self, query: str, ctx: RequestContext) -> bool: ...


class SkillBase(abc.ABC):
    """
    Abstract base class for all skills. Inherit from this rather than
    implementing SkillProtocol directly to get the common validation logic.

    Subclasses must define:
        name: str               — unique identifier for logging and routing
        version: str            — semantic version ("1.0", "2.1")
        TOOL_PERMISSIONS: frozenset[str]  — all tools this skill may invoke.
                                  A skill must never invoke a tool not in
                                  this set (SK-3 boundary violation).

    Subclasses must implement:
        run(query, ctx, chunks) -> Answer
        can_handle(query, ctx) -> bool
    """

    name: str = "base"
    version: str = "1.0"
    TOOL_PERMISSIONS: frozenset[str] = frozenset()

    @abc.abstractmethod
    async def run(
        self,
        query: str,
        ctx: RequestContext,
        chunks: list[Chunk],
    ) -> Answer:
        """
        Execute the skill for the given query and retrieved chunks.

        The skill must:
          - Only invoke tools listed in TOOL_PERMISSIONS.
          - Only invoke tools for which ctx.has_tool_permission() returns True.
          - Not call the retriever (chunks are already provided).
          - Return a definitive action: "answer", "refuse", "escalate", "clarify".
          - Return a refusal (not silence) for inputs it cannot handle.
        """
        ...

    @abc.abstractmethod
    def can_handle(self, query: str, ctx: RequestContext) -> bool:
        """
        Return True if this skill is appropriate for the given query
        and context. Used by SkillRouter for selection.
        """
        ...

    def _check_permission(self, tool: str, ctx: RequestContext) -> bool:
        """
        Return True if the context has permission to use this tool AND
        the tool is within this skill's declared permission set.

        A tool that is in ctx.tool_permissions but not in TOOL_PERMISSIONS
        returns False — the skill should not use tools outside its declared scope
        even if the user has the permission. (SK-3 boundary gate.)
        """
        if tool not in self.TOOL_PERMISSIONS:
            return False
        return ctx.has_tool_permission(tool)

    def _refuse(self, reason: str) -> Answer:
        """Convenience method: produce a structured refusal."""
        return Answer(action="refuse", text=reason)

    def _escalate(self, reason: str) -> Answer:
        """Convenience method: produce a structured escalation."""
        return Answer(action="escalate", text=reason)

    def _clarify(self, question: str) -> Answer:
        """Convenience method: request clarification."""
        return Answer(action="clarify", text=question)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, version={self.version!r})"
