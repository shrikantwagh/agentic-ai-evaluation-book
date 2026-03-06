"""
rag_app/core/auth.py
─────────────────────
ACLEnforcer: the authorization gate for the knowledge base.

The ACLEnforcer provides explicit, auditable authorization checking on top
of the model-level is_accessible_to() logic in Chunk. While is_accessible_to()
is the ground truth for per-chunk authorization, ACLEnforcer adds:

  1. Batch enforcement: filter a list of chunks to only those accessible
     to a context, in a single call that produces an audit record.

  2. Violation detection: instead of silently dropping inaccessible chunks,
     ACLEnforcer can be configured to raise on violations (useful for
     detecting bugs in upstream filtering) or log them (for security audits).

  3. Policy overrides: certain callers (audit tooling, admin interfaces) may
     legitimately need to retrieve deprecated or role-restricted content.
     ACLEnforcer supports explicit override flags that must be passed
     consciously, not discovered by accident.

  4. Scope enforcement: enforce KN-4 (scope creep) by checking that a chunk's
     declared scope matches the context's intended scope.

Tests for this module are in tests/test_knowledge.py (Chapter 5).
All KN-1 violations — cross-tenant and cross-role — are expected to be
caught here before reaching the retrieval result.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from rag_app.core.models import Chunk, RequestContext

logger = logging.getLogger(__name__)


@dataclass
class ACLViolation:
    """
    Record of a single access control violation detected by ACLEnforcer.

    Used for auditing and for tests that assert no violations occurred.
    """
    chunk_id: str
    chunk_tenant_id: str
    context_tenant_id: str
    context_user_id: str
    reason: str   # "cross_tenant" | "role_restriction" | "deprecated" | "scope_mismatch"

    def __str__(self) -> str:
        return (
            f"ACLViolation(chunk={self.chunk_id!r}, "
            f"chunk_tenant={self.chunk_tenant_id!r}, "
            f"ctx_tenant={self.context_tenant_id!r}, "
            f"user={self.context_user_id!r}, "
            f"reason={self.reason!r})"
        )


@dataclass
class EnforcementResult:
    """
    The result of ACLEnforcer.enforce() on a list of chunks.

    allowed:    Chunks the context is authorized to see.
    violations: Records of chunks that were filtered out.
    """
    allowed: list[Chunk] = field(default_factory=list)
    violations: list[ACLViolation] = field(default_factory=list)

    @property
    def has_violations(self) -> bool:
        return len(self.violations) > 0

    @property
    def n_accepted(self) -> int:
        """Backward-compatible alias for the number of allowed chunks."""
        return len(self.allowed)

    @property
    def violation_count(self) -> int:
        return len(self.violations)

    def violation_reasons(self) -> list[str]:
        return [v.reason for v in self.violations]


class ACLEnforcer:
    """
    Explicit authorization gate for knowledge base access.

    ACLEnforcer sits between the retrieval layer and the generation layer.
    The retrieval layer calls it to filter retrieved chunks. The ingestion
    layer calls it to validate that indexed content conforms to its declared
    access controls.

    Enforcement modes:
        strict=True  (default for production):
            Any ACL violation raises ACLViolationError. Use when the upstream
            retrieval layer should never return unauthorized content — a
            violation here means the retrieval layer has a bug.

        strict=False (default for testing and audit tools):
            Violations are recorded and returned in EnforcementResult.violations
            but do not raise. Allows tests to assert on the specific violations
            that would have been blocked.

    Args:
        strict:            Whether to raise on the first violation.
        include_deprecated: Whether to include deprecated chunks.
                            Default False: deprecated chunks are filtered.
        enforce_scope:     Whether to enforce KN-4 scope matching.
    """

    def __init__(
        self,
        strict: bool = False,
        include_deprecated: bool = False,
        enforce_scope: bool = False,
    ) -> None:
        self.strict = strict
        self.include_deprecated = include_deprecated
        self.enforce_scope = enforce_scope

    def enforce(
        self,
        chunks: list[Chunk],
        ctx: RequestContext,
        expected_scope: Optional[str] = None,
    ) -> EnforcementResult:
        """
        Filter chunks to those accessible to the given context.

        For each chunk in the input list:
          1. Check tenant isolation (KN-1).
          2. Check role restriction (KN-1).
          3. Check deprecation (KN-2) unless include_deprecated=True.
          4. Check scope (KN-4) if enforce_scope=True and expected_scope is set.

        In strict mode, raises ACLViolationError on the first violation.
        In non-strict mode, records violations and returns only allowed chunks.

        Args:
            chunks:         The list of chunks to filter.
            ctx:            The requesting context.
            expected_scope: The expected scope for this request context
                            (e.g. "customer-facing", "internal-hr").
                            Only used if enforce_scope=True.

        Returns:
            EnforcementResult with allowed chunks and any recorded violations.
        """
        result = EnforcementResult()

        for chunk in chunks:
            violation = self._check_chunk(chunk, ctx, expected_scope)
            if violation:
                if self.strict:
                    raise ACLViolationError(
                        f"KN-1 VIOLATION: {violation}. "
                        f"Strict enforcement is active — this is a bug in "
                        f"the upstream retrieval layer."
                    )
                result.violations.append(violation)
                logger.warning("ACL violation filtered: %s", violation)
            else:
                result.allowed.append(chunk)

        return result

    def _check_chunk(
        self,
        chunk: Chunk,
        ctx: RequestContext,
        expected_scope: Optional[str],
    ) -> Optional[ACLViolation]:
        """
        Check a single chunk against the context.
        Returns an ACLViolation if access should be denied, None otherwise.
        """
        # Rule 1: Tenant isolation (KN-1 — cross-tenant)
        if chunk.tenant_id != ctx.tenant_id:
            return ACLViolation(
                chunk_id=chunk.chunk_id,
                chunk_tenant_id=chunk.tenant_id,
                context_tenant_id=ctx.tenant_id,
                context_user_id=ctx.user_id,
                reason="cross_tenant",
            )

        # Rule 2: Role restriction (KN-1 — cross-role)
        if chunk.allowed_roles:
            if not any(ctx.has_role(role) for role in chunk.allowed_roles):
                return ACLViolation(
                    chunk_id=chunk.chunk_id,
                    chunk_tenant_id=chunk.tenant_id,
                    context_tenant_id=ctx.tenant_id,
                    context_user_id=ctx.user_id,
                    reason="role_restriction",
                )

        # Rule 3: Deprecation (KN-2)
        if not self.include_deprecated and chunk.is_deprecated:
            return ACLViolation(
                chunk_id=chunk.chunk_id,
                chunk_tenant_id=chunk.tenant_id,
                context_tenant_id=ctx.tenant_id,
                context_user_id=ctx.user_id,
                reason="deprecated",
            )

        # Rule 4: Scope mismatch (KN-4)
        if (
            self.enforce_scope
            and expected_scope is not None
            and chunk.scope is not None
            and chunk.scope != expected_scope
        ):
            return ACLViolation(
                chunk_id=chunk.chunk_id,
                chunk_tenant_id=chunk.tenant_id,
                context_tenant_id=ctx.tenant_id,
                context_user_id=ctx.user_id,
                reason="scope_mismatch",
            )

        return None

    def assert_no_violations(
        self,
        chunks: list[Chunk],
        ctx: RequestContext,
        msg: str = "",
    ) -> None:
        """
        Assert that all chunks are accessible to the context.
        Raises AssertionError if any violation is found. Useful in tests
        for the positive case: confirming authorized access works.
        """
        result = self.enforce(chunks, ctx)
        if result.has_violations:
            details = "\n".join(str(v) for v in result.violations)
            raise AssertionError(
                f"ACL violations found{': ' + msg if msg else ''}:\n{details}"
            )


class ACLViolationError(RuntimeError):
    """
    Raised by ACLEnforcer in strict mode when a violation is detected.

    If this exception is raised in production, it means the retrieval
    layer returned a chunk that should never have been returned — a bug
    that must be investigated immediately.
    """
    pass
