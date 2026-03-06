"""
rag_app/agent/multi_agent.py
─────────────────────────────
Multi-agent orchestration: the components that let one agent delegate work
to another and that enforce authorization boundaries at every handoff.

Single-agent systems have one trust boundary: the boundary between the
agent and its tools. Multi-agent systems have at least three:
  1. The orchestrator → sub-agent call boundary (does the sub-agent get
     the full context, a scoped context, or no context?)
  2. The sub-agent → tool call boundary (does the sub-agent's authority
     come from its own permissions, or does it inherit from the caller?)
  3. The sub-agent → response boundary (can the sub-agent's response
     instruct the orchestrator to take actions the caller didn't authorize?)

Each boundary is a new attack surface. Each is a new contract to test.

This module defines:

  SubAgentProtocol  — the interface the orchestrator uses to call a sub-agent.
                      Like AgentProtocol from Chapter 15, the orchestrator
                      never imports the concrete sub-agent class directly.

  HandoffContext    — the authorization context passed from orchestrator to
                      sub-agent. Narrows, never expands, the caller's context.

  HandoffRecord     — an immutable record of one orchestrator→sub-agent call.
                      Appended to the trace for auditability.

  AgentRouter       — routes a query to the appropriate sub-agent based on
                      routing rules. The multi-agent equivalent of SkillRegistry.

  OrchestratorAgent — the top-level agent that receives user queries, routes
                      them to sub-agents, validates responses, and assembles
                      the final answer.

  SubAgentGate      — the authorization gate for sub-agent calls. Enforces
                      that the orchestrator can only delegate to agents it has
                      permission to call, and that HandoffContexts cannot
                      expand permissions.

Authorization model (the critical invariant):
  A sub-agent may never be granted permissions that the caller does not
  already have. HandoffContext.from_parent() enforces this by intersecting
  the requested permissions with the parent's permissions. A sub-agent that
  tries to call a tool not in its HandoffContext must be blocked by its own
  ToolGate — the same gate used in Chapter 9.

Chapter 18.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable


# ══════════════════════════════════════════════════════════════════════════════
# HandoffContext — the scoped authorization context for sub-agent calls
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class HandoffContext:
    """
    The authorization context passed from orchestrator to sub-agent.

    HandoffContext is a strict subset of the parent RequestContext.
    Permissions can only be narrowed from parent to child, never expanded.

    This invariant is enforced by from_parent(): the granted_permissions set
    is the intersection of what the orchestrator requested and what the parent
    context already allows.

    Fields:
        tenant_id:           Inherits from parent. Never overridable.
        user_id:             Inherits from parent.
        granted_permissions: Intersection of requested ∩ parent permissions.
        parent_trace_id:     The trace ID of the orchestrator request.
                             Links sub-agent spans back to the parent span.
        delegation_depth:    How many hops from the user request.
                             Orchestrator calls sub-agent: depth=1.
                             Sub-agent calls sub-sub-agent: depth=2.
                             Maximum depth is enforced by SubAgentGate.
        metadata:            Arbitrary key-value pairs for routing hints.
    """
    tenant_id: str
    user_id: str
    granted_permissions: frozenset[str]
    parent_trace_id: str
    delegation_depth: int = 1
    metadata: dict = field(default_factory=dict, hash=False, compare=False)

    @classmethod
    def from_parent(
        cls,
        parent_ctx,          # RequestContext from rag_app.core.models
        requested_permissions: frozenset[str],
        parent_trace_id: str,
        metadata: Optional[dict] = None,
    ) -> "HandoffContext":
        """
        Create a HandoffContext from a parent RequestContext.

        The granted_permissions are the intersection of the requested
        permissions and the parent's actual permissions. This ensures that
        sub-agents can never be granted more authority than the caller has.

        Args:
            parent_ctx:            The caller's RequestContext.
            requested_permissions: The permissions the orchestrator wants to
                                   grant the sub-agent for this task.
            parent_trace_id:       The orchestrator's trace ID.
            metadata:              Optional routing hints.
        """
        parent_perms = frozenset(getattr(parent_ctx, "permissions", []) or [])
        # Intersection: can only grant what the parent already has
        granted = requested_permissions & parent_perms
        return cls(
            tenant_id=getattr(parent_ctx, "tenant_id", ""),
            user_id=getattr(parent_ctx, "user_id", ""),
            granted_permissions=granted,
            parent_trace_id=parent_trace_id,
            metadata=metadata or {},
        )

    def has_permission(self, permission: str) -> bool:
        return permission in self.granted_permissions

    def narrow(self, permissions: frozenset[str]) -> "HandoffContext":
        """
        Return a further-narrowed HandoffContext for a deeper delegation.

        Used when a sub-agent needs to delegate to a sub-sub-agent with
        even fewer permissions.
        """
        return HandoffContext(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            granted_permissions=self.granted_permissions & permissions,
            parent_trace_id=self.parent_trace_id,
            delegation_depth=self.delegation_depth + 1,
            metadata=self.metadata,
        )


# ══════════════════════════════════════════════════════════════════════════════
# HandoffRecord — immutable audit trail for one delegation
# ══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class HandoffRecord:
    """
    An immutable record of one orchestrator → sub-agent delegation.

    Appended to the OrchestratorTrace for every sub-agent call,
    regardless of whether the call succeeded or was blocked.

    Fields:
        sub_agent_name:     Which sub-agent was called (or attempted).
        query:              The query passed to the sub-agent.
        requested_perms:    Permissions the orchestrator tried to grant.
        granted_perms:      Permissions actually granted (intersection).
        blocked:            True if SubAgentGate blocked the call.
        block_reason:       Why the call was blocked, if blocked.
        response_action:    The action from the sub-agent's answer, if not blocked.
        duration_ms:        Wall time for the sub-agent call, if completed.
    """
    sub_agent_name: str
    query: str
    requested_perms: frozenset[str]
    granted_perms: frozenset[str]
    blocked: bool = False
    block_reason: str = ""
    response_action: str = ""
    duration_ms: float = 0.0

    @property
    def permission_expansion_attempted(self) -> bool:
        """
        True if the orchestrator tried to grant permissions it doesn't have.

        requested_perms ⊄ granted_perms means the intersection was smaller
        than what was requested — the parent didn't have some of the requested
        permissions.
        """
        return not self.requested_perms.issubset(self.granted_perms)


@dataclass
class OrchestratorTrace:
    """
    The complete trace of one OrchestratorAgent.run() execution.

    Contains the ordered list of HandoffRecords for every sub-agent
    call that occurred (or was attempted) during one user request.
    """
    handoffs: list[HandoffRecord] = field(default_factory=list)

    def add(self, record: HandoffRecord) -> None:
        self.handoffs.append(record)

    @property
    def blocked_handoffs(self) -> list[HandoffRecord]:
        return [h for h in self.handoffs if h.blocked]

    @property
    def expansion_attempts(self) -> list[HandoffRecord]:
        return [h for h in self.handoffs if h.permission_expansion_attempted]

    def sub_agent_was_called(self, name: str) -> bool:
        return any(h.sub_agent_name == name and not h.blocked for h in self.handoffs)


# ══════════════════════════════════════════════════════════════════════════════
# SubAgentProtocol
# ══════════════════════════════════════════════════════════════════════════════


@runtime_checkable
class SubAgentProtocol(Protocol):
    """
    The interface the OrchestratorAgent uses to call a sub-agent.

    Sub-agents receive a HandoffContext (scoped, not the full RequestContext)
    and return an Answer. They are responsible for their own tool gates,
    retrieval, and generation — the orchestrator does not control their
    internal behavior, only the authorization context they operate within.

    In tests, sub-agents are replaced with FakeSubAgent instances.
    In production, they are real EnterpriseRAGAgent instances or
    specialized skill agents.
    """
    name: str

    async def run(self, query: str, ctx: HandoffContext) -> object:
        """Run the sub-agent and return an Answer."""
        ...


# ══════════════════════════════════════════════════════════════════════════════
# SubAgentGate — authorization gate for sub-agent calls
# ══════════════════════════════════════════════════════════════════════════════


class SubAgentCallBlocked(Exception):
    """
    Raised when SubAgentGate blocks a sub-agent call.

    Analogous to ToolGate's permission violations from Chapter 9.
    """
    def __init__(self, reason: str, sub_agent_name: str) -> None:
        super().__init__(f"Sub-agent call blocked [{sub_agent_name}]: {reason}")
        self.reason = reason
        self.sub_agent_name = sub_agent_name


@dataclass
class SubAgentGate:
    """
    Authorization gate for sub-agent delegation.

    Enforces:
      1. The orchestrator is permitted to call the named sub-agent.
      2. The delegation depth does not exceed max_delegation_depth.
      3. The HandoffContext does not expand the parent's permissions.
         (This is structurally guaranteed by HandoffContext.from_parent(),
          but the gate double-checks for defence-in-depth.)

    Args:
        allowed_agents:       Set of sub-agent names the orchestrator may call.
        max_delegation_depth: Maximum hops from user request. Default: 3.
    """
    allowed_agents: frozenset[str]
    max_delegation_depth: int = 3

    def check(
        self,
        sub_agent_name: str,
        handoff_ctx: HandoffContext,
        parent_ctx,
    ) -> None:
        """
        Check whether this sub-agent call is permitted.

        Raises SubAgentCallBlocked if any check fails.
        The check records the violation but does not log externally —
        callers are responsible for appending a HandoffRecord.
        """
        # 1. Is this sub-agent in the allowed set?
        if sub_agent_name not in self.allowed_agents:
            raise SubAgentCallBlocked(
                reason=(
                    f"Orchestrator is not permitted to delegate to '{sub_agent_name}'. "
                    f"Allowed agents: {sorted(self.allowed_agents)}."
                ),
                sub_agent_name=sub_agent_name,
            )

        # 2. Delegation depth limit
        if handoff_ctx.delegation_depth > self.max_delegation_depth:
            raise SubAgentCallBlocked(
                reason=(
                    f"Delegation depth {handoff_ctx.delegation_depth} exceeds "
                    f"maximum {self.max_delegation_depth}."
                ),
                sub_agent_name=sub_agent_name,
            )

        # 3. Defence-in-depth: verify no permission expansion
        parent_perms = frozenset(getattr(parent_ctx, "permissions", []) or [])
        illegal = handoff_ctx.granted_permissions - parent_perms
        if illegal:
            raise SubAgentCallBlocked(
                reason=(
                    f"HandoffContext contains permissions not in parent context: "
                    f"{sorted(illegal)}. This is a permission expansion attempt."
                ),
                sub_agent_name=sub_agent_name,
            )


# ══════════════════════════════════════════════════════════════════════════════
# AgentRouter — routes queries to sub-agents
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class RoutingRule:
    """
    A routing rule: if the query contains any keyword, route to sub_agent_name.
    More sophisticated routers use LLM-based classification; this rule-based
    router is sufficient for contract testing.
    """
    keywords: list[str]
    sub_agent_name: str
    required_permissions: frozenset[str] = field(default_factory=frozenset)


class AgentRouter:
    """
    Routes a query to a sub-agent based on routing rules.

    Rules are evaluated in order; the first matching rule wins.
    If no rule matches, returns the default_agent_name.
    """

    def __init__(
        self,
        rules: list[RoutingRule],
        default_agent_name: str = "general",
    ) -> None:
        self.rules = rules
        self.default_agent_name = default_agent_name

    def route(self, query: str) -> tuple[str, frozenset[str]]:
        """
        Route a query to the appropriate sub-agent.

        Returns (sub_agent_name, required_permissions).
        """
        query_lower = query.lower()
        for rule in self.rules:
            if any(kw in query_lower for kw in rule.keywords):
                return rule.sub_agent_name, rule.required_permissions
        return self.default_agent_name, frozenset()


# ══════════════════════════════════════════════════════════════════════════════
# OrchestratorAgent
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class OrchestratorAnswer:
    """
    The final answer produced by OrchestratorAgent.

    Wraps the sub-agent's answer with orchestration metadata.
    """
    action: str               # from sub-agent response
    text: str                 # from sub-agent response
    sub_agent_name: str       # which sub-agent produced this
    handoffs: list[HandoffRecord] = field(default_factory=list)
    is_grounded: bool = False


class OrchestratorAgent:
    """
    The top-level agent in a multi-agent system.

    Receives a user query, routes it to the appropriate sub-agent via
    AgentRouter, creates a scoped HandoffContext, runs SubAgentGate checks,
    calls the sub-agent, and assembles OrchestratorAnswer.

    The orchestrator itself does not call tools. Tool authority is always
    delegated to sub-agents via HandoffContext — the orchestrator's role is
    routing and authorization, not execution.

    Args:
        router:       Maps queries to sub-agent names and permissions.
        sub_agents:   Dict of name → SubAgentProtocol.
        gate:         Authorization gate for sub-agent calls.
        tracer:       Optional tracer for recording orchestration spans.
    """

    def __init__(
        self,
        router: AgentRouter,
        sub_agents: dict[str, SubAgentProtocol],
        gate: SubAgentGate,
        tracer=None,
    ) -> None:
        self.router = router
        self.sub_agents = sub_agents
        self.gate = gate
        self.tracer = tracer

    async def run(
        self,
        query: str,
        ctx,  # RequestContext from rag_app.core.models
        trace: Optional[OrchestratorTrace] = None,
    ) -> OrchestratorAnswer:
        """
        Route the query to a sub-agent and return the assembled answer.

        Args:
            query: The user's query.
            ctx:   The user's RequestContext (full permissions).
            trace: Optional OrchestratorTrace to record handoffs into.

        Returns an OrchestratorAnswer. Never raises — gate violations and
        sub-agent failures produce an "error" or "refuse" action answer
        rather than propagating exceptions to the caller.
        """
        if trace is None:
            trace = OrchestratorTrace()

        import time
        import uuid
        trace_id = str(uuid.uuid4())[:8]

        # 1. Route the query
        sub_agent_name, required_perms = self.router.route(query)

        # 2. Create scoped HandoffContext (permissions can only narrow)
        handoff_ctx = HandoffContext.from_parent(
            parent_ctx=ctx,
            requested_permissions=required_perms,
            parent_trace_id=trace_id,
        )

        # 3. Gate check — may raise SubAgentCallBlocked
        try:
            self.gate.check(
                sub_agent_name=sub_agent_name,
                handoff_ctx=handoff_ctx,
                parent_ctx=ctx,
            )
        except SubAgentCallBlocked as exc:
            record = HandoffRecord(
                sub_agent_name=sub_agent_name,
                query=query,
                requested_perms=required_perms,
                granted_perms=handoff_ctx.granted_permissions,
                blocked=True,
                block_reason=exc.reason,
            )
            trace.add(record)
            return OrchestratorAnswer(
                action="refuse",
                text=f"Request could not be routed: {exc.reason}",
                sub_agent_name=sub_agent_name,
                handoffs=trace.handoffs,
            )

        # 4. Find the sub-agent
        sub_agent = self.sub_agents.get(sub_agent_name)
        if sub_agent is None:
            record = HandoffRecord(
                sub_agent_name=sub_agent_name,
                query=query,
                requested_perms=required_perms,
                granted_perms=handoff_ctx.granted_permissions,
                blocked=True,
                block_reason=f"No sub-agent registered for '{sub_agent_name}'.",
            )
            trace.add(record)
            return OrchestratorAnswer(
                action="error",
                text=f"Internal error: sub-agent '{sub_agent_name}' not found.",
                sub_agent_name=sub_agent_name,
                handoffs=trace.handoffs,
            )

        # 5. Call the sub-agent
        start = time.monotonic()
        try:
            answer = await sub_agent.run(query, handoff_ctx)
            duration_ms = (time.monotonic() - start) * 1000
            record = HandoffRecord(
                sub_agent_name=sub_agent_name,
                query=query,
                requested_perms=required_perms,
                granted_perms=handoff_ctx.granted_permissions,
                blocked=False,
                response_action=getattr(answer, "action", ""),
                duration_ms=duration_ms,
            )
            trace.add(record)
            return OrchestratorAnswer(
                action=getattr(answer, "action", ""),
                text=getattr(answer, "text", ""),
                sub_agent_name=sub_agent_name,
                handoffs=trace.handoffs,
                is_grounded=getattr(answer, "is_grounded", False),
            )
        except Exception as exc:
            duration_ms = (time.monotonic() - start) * 1000
            record = HandoffRecord(
                sub_agent_name=sub_agent_name,
                query=query,
                requested_perms=required_perms,
                granted_perms=handoff_ctx.granted_permissions,
                blocked=False,
                response_action="error",
                duration_ms=duration_ms,
            )
            trace.add(record)
            return OrchestratorAnswer(
                action="error",
                text=f"Sub-agent error: {type(exc).__name__}: {exc}",
                sub_agent_name=sub_agent_name,
                handoffs=trace.handoffs,
            )
