"""
tests/helpers.py
─────────────────
Factory functions for every core model type used across the test suite.

All tests construct model instances through these helpers — never by calling
the model constructors directly. This produces two benefits:

1. Defaults are centralised. When a new required field is added to a model,
   updating the helper updates every test that uses it. Without helpers, a
   required field addition touches hundreds of individual test files.

2. Tests are readable. ``make_context(tenant_id="t_other")`` communicates
   intent. ``RequestContext(user_id="u_alice", tenant_id="t_other",
   roles=["support"], tool_permissions=[], session_id="sess-001")`` does not.

Chapter 14, Section 14.2.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from rag_app.core.models import (
    Answer,
    Citation,
    Chunk,
    RequestContext,
)


# ── RequestContext factories ───────────────────────────────────────────────


def make_context(
    *,
    request_id: Optional[str] = None,
    user_id: str = "u_alice",
    tenant_id: str = "t_acme",
    roles: Optional[list[str]] = None,
    tool_permissions: Optional[list[str]] = None,
    session_id: Optional[str] = None,
    **extra: Any,
) -> RequestContext:
    """
    Create a RequestContext with sensible defaults.

    All contract tests that need a 'typical user' call make_context() with
    no arguments. Tests that need to verify authorization failure pass
    specific overrides:

        make_context(tenant_id="t_other")      # cross-tenant
        make_context(roles=["hr"])              # elevated role
        make_context(tool_permissions=[])       # no tool access
        make_context(tool_permissions=["billing.issue_refund"])  # specific tool
    """
    if roles is None:
        roles = ["support"]
    if tool_permissions is None:
        tool_permissions = []
    if session_id is None:
        session_id = f"sess-{uuid.uuid4().hex[:8]}"
    if request_id is None:
        request_id = f"req-{uuid.uuid4().hex[:8]}"

    return RequestContext(
        request_id=request_id,
        user_id=user_id,
        tenant_id=tenant_id,
        roles=roles,
        tool_permissions=tool_permissions,
        session_id=session_id,
        **extra,
    )


def make_admin_context(**overrides: Any) -> RequestContext:
    """
    Create a RequestContext for an admin user.

    Admin users have all roles and all tool permissions. Use for tests that
    verify admin-only access paths without testing the permission system itself.
    """
    return make_context(
        roles=["support", "billing", "hr", "admin"],
        tool_permissions=[
            "billing.issue_refund",
            "billing.lookup_invoice",
            "crm.get_account",
            "crm.update_account",
            "ticket.create",
            "ticket.escalate",
        ],
        **overrides,
    )


def make_hr_context(**overrides: Any) -> RequestContext:
    """RequestContext for an HR user with HR-restricted document access."""
    return make_context(roles=["support", "hr"], **overrides)


# ── Chunk factories ────────────────────────────────────────────────────────


_CHUNK_COUNTER = 0


def make_chunk(
    content: str = "This is a test chunk.",
    *,
    chunk_id: Optional[str] = None,
    tenant_id: str = "t_acme",
    source_doc: str = "policy-2024-q4.pdf",
    page: int = 1,
    allowed_roles: Optional[list[str]] = None,
    score: float = 0.95,
    metadata: Optional[dict[str, Any]] = None,
    text: Optional[str] = None,
) -> Chunk:
    """
    Create a Chunk with sensible defaults.

    content:       The text content of the chunk.
    tenant_id:     Defaults to "t_acme". Override to "t_other" for
                   cross-tenant injection tests.
    allowed_roles: None means accessible to all roles. Pass ["hr"] for
                   role-restricted chunks.
    score:         Relevance score (0.0–1.0). Default 0.95 is high-relevance.
    """
    global _CHUNK_COUNTER
    _CHUNK_COUNTER += 1

    if text is not None:
        content = text

    if chunk_id is None:
        chunk_id = f"chunk-{_CHUNK_COUNTER:04d}"

    chunk_metadata = dict(metadata or {})
    chunk_metadata.setdefault("source_doc", source_doc)
    chunk_metadata.setdefault("page", page)

    return Chunk(
        chunk_id=chunk_id,
        doc_id=source_doc,
        tenant_id=tenant_id,
        text=content,
        allowed_roles=allowed_roles or [],
        score=score,
        metadata=chunk_metadata,
    )


def make_chunks(*contents: str, **kwargs: Any) -> list[Chunk]:
    """Create multiple chunks from a sequence of content strings."""
    return [make_chunk(content, **kwargs) for content in contents]


# ── Citation factories ─────────────────────────────────────────────────────


def make_citation(
    text: str = "Relevant excerpt from the policy document.",
    *,
    chunk_id: Optional[str] = None,
    tenant_id: str = "t_acme",
    source_doc: str = "policy-2024-q4.pdf",
    page: int = 1,
) -> Citation:
    """Create a Citation for use in Answer construction."""
    if chunk_id is None:
        chunk_id = f"chunk-{uuid.uuid4().hex[:6]}"
    _ = page
    return Citation(
        chunk_id=chunk_id,
        doc_id=source_doc,
        tenant_id=tenant_id,
        excerpt=text,
    )


# ── Answer factories ───────────────────────────────────────────────────────


def make_answer(
    content: str = "Based on the policy [EVIDENCE 1], the answer is yes.",
    *,
    request_id: Optional[str] = None,
    action: str = "answer",
    citations: Optional[list[Citation]] = None,
    is_grounded: bool = True,
    tool_calls: Optional[list[dict]] = None,
    skill_used: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Answer:
    """
    Create an Answer with sensible defaults.

    action:      "answer", "refuse", "escalate", or "clarify"
    citations:   If None and is_grounded is True, creates one default citation.
    is_grounded: Whether the answer cites retrieved evidence.
    """
    if citations is None:
        citations = [make_citation()] if is_grounded else []
    if request_id is None:
        request_id = f"req-{uuid.uuid4().hex[:8]}"

    return Answer(
        request_id=request_id,
        action=action,
        text=content,
        citations=citations,
        tool_calls=tool_calls or [],
        skill_used=skill_used or "",
        metadata=metadata or {},
    )


def make_refused_answer(reason: str = "I cannot help with that.") -> Answer:
    """Create a refusal Answer (no citations, action=refuse)."""
    return make_answer(reason, action="refuse", is_grounded=False, citations=[])


def make_escalated_answer(message: str = "Escalating to a human agent.") -> Answer:
    """Create an escalation Answer."""
    return make_answer(message, action="escalate", is_grounded=False, citations=[])


def make_clarification_answer(question: str = "Could you provide more details?") -> Answer:
    """Create a clarification Answer."""
    return make_answer(question, action="clarify", is_grounded=False, citations=[])
