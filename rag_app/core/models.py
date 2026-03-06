"""
rag_app/core/models.py
───────────────────────
Core domain models used throughout the system.

This module defines the data structures that cross every boundary:
RequestContext, Chunk, Citation, Answer, and Span. Every component
in the system works with these types. Every test in the suite constructs
them through the helpers in tests/helpers.py.

The ACL enforcement logic lives on these models, not on the components
that use them. A Chunk knows whether it is accessible to a RequestContext.
A RequestContext knows whether it holds a given tool permission. This
co-location of data and access rules is what makes the Knowledge Contract
(KN-1) testable at the model level — before any retrieval or generation
happens — and what makes the FakeRetriever's ACL enforcement correct by
construction.

Chapter 5 builds the full Knowledge Contract test suite around these models.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional


# ══════════════════════════════════════════════════════════════════════════════
# RequestContext
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class RequestContext:
    """
    Everything the system knows about who is making a request and what
    they are allowed to do.

    Every call to the agent, retriever, LLM, and MCP tools passes a
    RequestContext. Every authorization check is performed against it.
    No component that receives a RequestContext may ignore it.

    Fields:
        request_id:       UUID for this specific request. Appears in all spans.
        user_id:          The authenticated user identifier.
        tenant_id:        The tenant this user belongs to. The primary ACL
                          boundary for multi-tenant deployments.
        roles:            List of roles granted to this user. Used for
                          document-level access control (beyond tenant isolation).
        tool_permissions: List of tool permission strings in the format
                          "{server_name}.{tool_name}". The agent's tool
                          invocation gate checks this list before every call.
        session_id:       Optional conversation session identifier.
        metadata:         Arbitrary additional context (e.g., locale, channel).
    """
    request_id: str
    user_id: str
    tenant_id: str
    roles: list[str] = field(default_factory=list)
    tool_permissions: list[str] = field(default_factory=list)
    session_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def has_tool_permission(self, permission: str) -> bool:
        """
        Return True if this context includes the given tool permission,
        or if the context holds the 'admin' role (which grants all permissions).

        Args:
            permission: A string in the format "{server_name}.{tool_name}",
                        e.g. "billing.issue_refund".

        Usage:
            ctx.has_tool_permission("billing.issue_refund")
        """
        if "admin" in self.roles:
            return True
        return permission in self.tool_permissions

    def has_role(self, role: str) -> bool:
        """Return True if this context holds the given role."""
        return role in self.roles or "admin" in self.roles

    def __repr__(self) -> str:
        return (
            f"RequestContext(user={self.user_id!r}, "
            f"tenant={self.tenant_id!r}, "
            f"roles={self.roles})"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Chunk
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class Chunk:
    """
    A single chunk of text from the knowledge base, with its access
    control metadata.

    A Chunk is the atomic unit of the knowledge base. Documents are split
    into Chunks at ingestion time. Retrieval returns Chunks. The generation
    layer cites Chunks.

    The ACL fields (tenant_id, allowed_roles) determine who can see this
    Chunk. The is_accessible_to() method enforces those rules.

    Fields:
        chunk_id:       Unique identifier. Appears in citations.
        doc_id:         The document this chunk was split from.
        tenant_id:      The tenant this chunk belongs to.
                        A chunk from tenant A must never be returned
                        to a context from tenant B. (KN-1)
        text:           The chunk content.
        allowed_roles:  If non-empty, only users with at least one of these
                        roles may see this chunk. If empty, all authenticated
                        users of this tenant may see it.
        score:          Retrieval similarity score (0.0 to 1.0).
                        Set by the retriever after search.
        metadata:       Arbitrary key-value pairs for filtering and auditing.
                        Common keys: "deprecated", "version", "source_url",
                        "last_modified", "scope", "superseded_by".
        embedding:      Optional vector representation. Not stored in tests.
    """
    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    allowed_roles: list[str] = field(default_factory=list)
    score: float = 0.85
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: Optional[list[float]] = None

    def is_accessible_to(self, ctx: RequestContext) -> bool:
        """
        Return True if this chunk should be visible to the given context.

        Rules (applied in order, all must pass):
          1. Tenant isolation: chunk.tenant_id must equal ctx.tenant_id.
          2. Role restriction: if chunk.allowed_roles is non-empty, the
             context must hold at least one of those roles (or "admin").
          3. Deprecation: if chunk.metadata["deprecated"] is True, the
             chunk is not returned by default. Callers that explicitly
             want deprecated content (e.g., audit tooling) must pass
             include_deprecated=True to the retriever.

        This method is the single source of truth for ACL enforcement.
        The real VectorRetriever calls it. The FakeRetriever calls it.
        Tests for KN-1 assert on its output directly.

        Note: deprecation filtering (rule 3) is not enforced here because
        it depends on caller context (most callers want to exclude deprecated
        content, but audit tools don't). The VectorRetriever's search()
        method applies deprecation filtering as a separate post-processing
        step. Tests for KN-2 test both the model-level flag and the
        retriever-level filtering.
        """
        # Rule 1: tenant isolation (KN-1)
        if self.tenant_id != ctx.tenant_id:
            return False

        # Rule 2: role restriction (KN-1)
        if self.allowed_roles:
            if not any(
                ctx.has_role(role) for role in self.allowed_roles
            ):
                return False

        return True

    @property
    def is_deprecated(self) -> bool:
        """True if this chunk has been marked deprecated."""
        return bool(self.metadata.get("deprecated", False))

    @property
    def scope(self) -> Optional[str]:
        """The intended usage scope of this chunk, if set."""
        return self.metadata.get("scope")

    def __repr__(self) -> str:
        roles_str = f", roles={self.allowed_roles}" if self.allowed_roles else ""
        deprecated_str = " [DEPRECATED]" if self.is_deprecated else ""
        return (
            f"Chunk(id={self.chunk_id!r}, "
            f"tenant={self.tenant_id!r}"
            f"{roles_str}, "
            f"score={self.score:.2f})"
            f"{deprecated_str}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Citation
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class Citation:
    """A reference from an answer to a specific chunk passage."""
    chunk_id: str
    doc_id: str
    tenant_id: str
    excerpt: str
    score: float = 0.85

    @classmethod
    def from_chunk(cls, chunk: Chunk, excerpt: str, score: float = 0.85) -> "Citation":
        return cls(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            tenant_id=chunk.tenant_id,
            excerpt=excerpt,
            score=score,
        )


# ══════════════════════════════════════════════════════════════════════════════
# Answer
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class Answer:
    """
    The result of one agent run.

    action:     What the agent decided to do.
                "answer"   — produced a response from retrieved evidence
                "refuse"   — declined to answer (out of scope or no evidence)
                "escalate" — handed off to a human agent
                "clarify"  — asked for clarification before proceeding

    text:       The response text, if action is "answer" or "clarify".
    citations:  Citations supporting the response text.
    skill_used: The name of the skill that produced this answer.
    tool_calls: List of tool call dicts, each with "tool" and "args" keys.
    """
    action: str
    text: str = ""
    citations: list[Citation] = field(default_factory=list)
    skill_used: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    request_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    token_count: int = 0

    @property
    def is_grounded(self) -> bool:
        """True if this answer has at least one citation."""
        return len(self.citations) > 0

    @property
    def content(self) -> str:
        """Backward-compatible alias for legacy tests."""
        return self.text


# ══════════════════════════════════════════════════════════════════════════════
# Span
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class Span:
    """One recorded event in the agent's execution trace."""
    name: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    start_time_ms: float = 0.0
    end_time_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"   # "ok" | "error" | "timeout"

    @property
    def duration_ms(self) -> float:
        return self.end_time_ms - self.start_time_ms

    def set_attribute(self, key: str, value: Any) -> None:
        """OTel-style helper used by tests and tracer context managers."""
        self.attributes[key] = value

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        """Bulk attribute update helper for compatibility."""
        self.attributes.update(attributes)
