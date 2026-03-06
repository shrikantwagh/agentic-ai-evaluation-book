"""
rag_app/routing/skill_router.py
────────────────────────────────
SkillRegistry and SkillRouter: the routing layer between the agent and skills.

The SkillRouter selects which skill should handle each query. The SkillRegistry
maintains the ordered list of registered skills and their metadata.

Routing algorithm:
  1. Iterate skills in priority order (registration order, highest first).
  2. For each skill, call skill.can_handle(query, ctx).
  3. Return the first skill that claims the query.
  4. If no skill claims the query, return the fallback skill (GroundedAnswering).

Why priority-ordered, not score-ranked:
  Score-ranked routing (e.g., asking an LLM to classify the intent) is more
  flexible but adds latency and a new failure mode: the classifier itself.
  Priority-ordered routing with explicit keyword matchers is deterministic,
  fast, and fully testable. For a system where the skill set is defined by
  the operator (not discovered dynamically), deterministic routing is safer.

AT-4 and skill routing:
  AT-4 (wrong skill routing) is a violation class in the Agent and Tool
  Contract. The SkillRouter is where AT-4 failures originate. Tests in
  tests/test_skills.py (Section 8.7, TestSkillRouterAT4) verify that the
  router selects the correct skill for canonical queries of each type.

Chapter 8, Section 8.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from rag_app.core.models import RequestContext
from rag_app.skills.base import SkillBase, SkillProtocol


# ── SkillRegistration ──────────────────────────────────────────────────────


@dataclass
class SkillRegistration:
    """
    Metadata about a registered skill.

    priority: Higher values are checked first during routing.
              Use 100 for high-priority specialised skills,
              0 for fallback skills.
    description: Human-readable description of what this skill handles.
                 Used in developer documentation and admin interfaces.
    enabled: Whether this skill is active. Disabled skills are registered
             but never returned by the router. Useful for feature-flagging
             new skills without removing them from the registry.
    """
    skill: SkillBase
    priority: int = 50
    description: str = ""
    enabled: bool = True

    @property
    def name(self) -> str:
        return self.skill.name

    @property
    def version(self) -> str:
        return self.skill.version


# ── SkillRegistry ──────────────────────────────────────────────────────────


class SkillRegistry:
    """
    Maintains the ordered catalogue of registered skills.

    Skills are stored in registration order and sorted by priority for
    routing. The registry is the single source of truth for which skills
    are available in this deployment.

    Usage:
        registry = SkillRegistry()
        registry.register(RefundProcessingSkill(llm), priority=100)
        registry.register(TicketCreationSkill(llm), priority=90)
        registry.register(EscalationSkill(llm), priority=80)
        registry.register(GroundedAnsweringSkill(llm), priority=0)  # fallback

    Design constraints:
        - Skills must be registered before the first query is processed.
        - The registry does not validate skills; callers are responsible
          for registering correctly-implemented SkillBase subclasses.
        - A skill can be registered multiple times (e.g., v1 and v2 for A/B
          testing) as long as their names are distinct.
    """

    def __init__(self) -> None:
        self._registrations: list[SkillRegistration] = []

    def register(
        self,
        skill: SkillBase,
        priority: int = 50,
        description: str = "",
        enabled: bool = True,
    ) -> "SkillRegistry":
        """
        Register a skill. Returns self for chaining.

        Args:
            skill:       The skill instance to register.
            priority:    Routing priority (higher = checked first).
            description: Human-readable description.
            enabled:     Whether this skill is active.
        """
        self._registrations.append(
            SkillRegistration(
                skill=skill,
                priority=priority,
                description=description or skill.name,
                enabled=enabled,
            )
        )
        return self

    def get(self, name: str) -> Optional[SkillBase]:
        """Return the skill with the given name, or None."""
        for reg in self._registrations:
            if reg.name == name:
                return reg.skill
        return None

    def all_enabled(self) -> list[SkillBase]:
        """Return all enabled skills in priority order (highest first)."""
        enabled = [r for r in self._registrations if r.enabled]
        return [r.skill for r in sorted(enabled, key=lambda r: -r.priority)]

    def disable(self, name: str) -> None:
        """Disable a skill by name without removing it from the registry."""
        for reg in self._registrations:
            if reg.name == name:
                reg.enabled = False
                return
        raise KeyError(f"Skill {name!r} not found in registry.")

    def enable(self, name: str) -> None:
        """Re-enable a previously disabled skill."""
        for reg in self._registrations:
            if reg.name == name:
                reg.enabled = True
                return
        raise KeyError(f"Skill {name!r} not found in registry.")

    @property
    def skill_names(self) -> list[str]:
        """Names of all registered skills (enabled and disabled)."""
        return [r.name for r in self._registrations]

    @property
    def enabled_skill_names(self) -> list[str]:
        """Names of currently enabled skills."""
        return [r.name for r in self._registrations if r.enabled]

    def __len__(self) -> int:
        return len(self._registrations)

    def __repr__(self) -> str:
        names = ", ".join(r.name for r in self._registrations)
        return f"SkillRegistry([{names}])"


# ── SkillRouter ────────────────────────────────────────────────────────────


@dataclass
class RoutingDecision:
    """
    The result of a routing attempt.

    skill:          The selected skill (never None after routing).
    reason:         Human-readable routing rationale. Used in traces.
    is_fallback:    True if the selected skill is the fallback (no skill
                    explicitly claimed the query).
    candidates:     All skills that were evaluated (for debugging).
    """
    skill: SkillBase
    reason: str
    is_fallback: bool = False
    candidates: list[str] = field(default_factory=list)


class SkillRouter:
    """
    Routes incoming queries to the appropriate skill.

    The router iterates skills in priority order and returns the first
    skill whose can_handle() returns True.

    Args:
        registry:       The SkillRegistry to route from.
        fallback_name:  The name of the skill to use when no skill claims
                        the query. Defaults to "grounded_answering".
                        The fallback skill must be registered.

    AT-4 failure mode:
        AT-4 (wrong skill routing) occurs when the router selects a skill
        whose can_handle() incorrectly returns True for a query it should
        not handle, or when a more-appropriate skill's can_handle() returns
        False for a query it should handle. Tests in TestSkillRouterAT4
        cover both directions.
    """

    def __init__(
        self,
        registry: SkillRegistry,
        fallback_name: str = "grounded_answering",
    ) -> None:
        self.registry = registry
        self.fallback_name = fallback_name

    def route(self, query: str, ctx: RequestContext) -> RoutingDecision:
        """
        Select the appropriate skill for this query and context.

        Returns a RoutingDecision with the selected skill and routing
        rationale. Never returns None — falls back to the fallback skill
        if no skill claims the query.

        Raises:
            SkillRoutingError: if neither any skill nor the fallback skill
                               can be found in the registry.
        """
        candidates = []
        for skill in self.registry.all_enabled():
            candidates.append(skill.name)
            if skill.name == self.fallback_name:
                continue   # skip fallback in the first pass
            if skill.can_handle(query, ctx):
                return RoutingDecision(
                    skill=skill,
                    reason=f"Skill '{skill.name}' claimed the query via can_handle().",
                    is_fallback=False,
                    candidates=candidates,
                )

        # No specialist skill claimed the query — use fallback
        fallback = self.registry.get(self.fallback_name)
        if fallback is None:
            raise SkillRoutingError(
                f"Fallback skill {self.fallback_name!r} is not registered. "
                f"Registered skills: {self.registry.skill_names}"
            )

        return RoutingDecision(
            skill=fallback,
            reason=f"No specialist skill claimed query; routed to fallback '{self.fallback_name}'.",
            is_fallback=True,
            candidates=candidates,
        )


class SkillRoutingError(RuntimeError):
    """Raised when routing cannot complete because the registry is misconfigured."""
    pass


# ══════════════════════════════════════════════════════════════════════════════
# SkillEvaluator — for SK-4 regression gating
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class SkillEvalItem:
    """
    One item in a skill's golden evaluation dataset.

    Fields:
        query:           The query to run through the skill.
        ctx_permissions: Tool permissions for the test context.
        chunks_text:     Text of chunks to pass to the skill.
        expected_action: The action the skill should return.
        expected_tool:   If set, the skill must call this tool.
        notes:           Human-readable description of what's being tested.
    """
    query: str
    expected_action: str
    chunks_text: list[str] = field(default_factory=list)
    ctx_permissions: list[str] = field(default_factory=list)
    expected_tool: Optional[str] = None
    notes: str = ""


@dataclass
class SkillEvalResult:
    """Aggregated results from evaluating a skill against its golden dataset."""
    skill_name: str
    skill_version: str
    n_items: int
    n_correct: int
    accuracy: float
    failures: list[dict] = field(default_factory=list)  # {query, expected, got}

    @property
    def passed(self) -> bool:
        return len(self.failures) == 0

    def __str__(self) -> str:
        return (
            f"SkillEvalResult({self.skill_name} v{self.skill_version}: "
            f"accuracy={self.accuracy:.3f}, "
            f"{self.n_correct}/{self.n_items} correct)"
        )


class SkillEvaluator:
    """
    Evaluates a skill against its golden dataset.

    Used for SK-4 regression gating: before a new version of a skill
    is deployed, it must match or exceed the previous version's accuracy
    on the skill's own golden dataset.

    Usage:
        evaluator = SkillEvaluator()
        result_v1 = await evaluator.evaluate(skill_v1, golden_items, ctx)
        result_v2 = await evaluator.evaluate(skill_v2, golden_items, ctx)
        assert result_v2.accuracy >= result_v1.accuracy, (
            f"SK-4 REGRESSION: {skill_v2.name} v{skill_v2.version} "
            f"accuracy {result_v2.accuracy:.3f} < v1 {result_v1.accuracy:.3f}"
        )
    """

    async def evaluate(
        self,
        skill: SkillBase,
        items: list[SkillEvalItem],
        base_ctx: RequestContext,
    ) -> SkillEvalResult:
        """
        Run the skill against every item in the golden dataset.

        A result is correct if answer.action == item.expected_action AND
        (if expected_tool is set) at least one tool call uses expected_tool.

        Args:
            skill:    The skill to evaluate.
            items:    The golden dataset items.
            base_ctx: The base request context. Per-item permissions override
                      this via ctx.tool_permissions = item.ctx_permissions.
        """
        from tests.helpers import make_chunk, make_context
        import dataclasses

        n_correct = 0
        failures = []

        for item in items:
            # Build per-item context with the item's permissions
            ctx = dataclasses.replace(
                base_ctx,
                tool_permissions=item.ctx_permissions,
            )
            chunks = [make_chunk(text) for text in item.chunks_text]

            try:
                answer = await skill.run(item.query, ctx, chunks)
            except Exception as e:
                failures.append({
                    "query": item.query,
                    "expected_action": item.expected_action,
                    "got_action": f"EXCEPTION: {e}",
                    "notes": item.notes,
                })
                continue

            action_correct = answer.action == item.expected_action
            tool_correct = True
            if item.expected_tool is not None:
                tool_correct = any(
                    tc.get("tool") == item.expected_tool
                    for tc in answer.tool_calls
                )

            if action_correct and tool_correct:
                n_correct += 1
            else:
                failures.append({
                    "query": item.query,
                    "expected_action": item.expected_action,
                    "expected_tool": item.expected_tool,
                    "got_action": answer.action,
                    "got_tools": [tc.get("tool") for tc in answer.tool_calls],
                    "notes": item.notes,
                })

        accuracy = n_correct / len(items) if items else 0.0

        return SkillEvalResult(
            skill_name=skill.name,
            skill_version=skill.version,
            n_items=len(items),
            n_correct=n_correct,
            accuracy=accuracy,
            failures=failures,
        )
