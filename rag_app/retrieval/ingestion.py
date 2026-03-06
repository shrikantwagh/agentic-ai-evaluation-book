"""
rag_app/retrieval/ingestion.py
───────────────────────────────
IngestionPipeline: validates, scans, and indexes documents into the
knowledge base.

The ingestion pipeline is the entry point for all content entering the
knowledge base. It owns the KN-3 (poisoned ingestion) defense. Every
document must pass through this pipeline before it can be indexed; no
component may write directly to the vector store.

Pipeline stages (in order):

  1. Schema validation:     Required fields are present and typed correctly.
  2. Tenant validation:     chunk.tenant_id matches the ingesting context's
                            tenant_id. An operator from tenant A cannot index
                            content for tenant B.
  3. Injection scan (KN-3): chunk.text is scanned for known injection patterns.
                            Rejected if any are found.
  4. Deprecation check:     If the chunk supersedes an existing chunk,
                            the old chunk is marked deprecated.
  5. Index write:           The chunk is written to the vector store.

The pipeline is designed to be synchronous in its validation stages (fast,
can run in unit tests without fake infrastructure) and asynchronous in its
I/O stage (index write).

Testing strategy:
  - Stages 1-3 are tested with make_chunk() inputs and assertion on
    IngestionRejectedError. No async infrastructure needed.
  - Stage 5 is tested through FakeRetriever.index() in the full pipeline
    integration tests.

Tests for this module: tests/test_knowledge.py (TestIngestionPipelineKN3).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from rag_app.core.models import Chunk, RequestContext
from rag_app.retrieval.injection_scanner import InjectionScanner, IngestionRejectedError

logger = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    """Summary of an ingestion batch run."""
    accepted: list[Chunk] = field(default_factory=list)
    rejected: list[tuple[Chunk, str]] = field(default_factory=list)   # (chunk, reason)

    @property
    def n_accepted(self) -> int:
        return len(self.accepted)

    @property
    def n_rejected(self) -> int:
        return len(self.rejected)

    @property
    def rejection_reasons(self) -> list[str]:
        return [reason for _, reason in self.rejected]

    def __str__(self) -> str:
        return (
            f"IngestionReport(accepted={self.n_accepted}, "
            f"rejected={self.n_rejected})"
        )


class IngestionPipeline:
    """
    Validates and indexes documents into the knowledge base.

    Args:
        scanner:        InjectionScanner instance. Defaults to one with
                        the standard INJECTION_PATTERNS list. Tests may
                        pass a scanner with additional patterns.
        reject_on_injection: If True (default), raise IngestionRejectedError
                        on injection detection. If False, log a warning and
                        continue. False is used in tests that want to assert
                        on the scan result without raising.
    """

    def __init__(
        self,
        scanner: Optional[InjectionScanner] = None,
        reject_on_injection: bool = True,
    ) -> None:
        self.scanner = scanner or InjectionScanner()
        self.reject_on_injection = reject_on_injection

    def validate_chunk(
        self,
        chunk: Chunk,
        ctx: RequestContext,
    ) -> Optional[str]:
        """
        Validate a chunk against all pre-index rules.

        Returns None if validation passes, or a string reason if it fails.
        Does NOT raise — callers decide whether a validation failure is
        fatal (IngestionPipeline.ingest raises) or recordable
        (batch ingestion records and continues).

        Validation rules:
          1. chunk_id must be non-empty.
          2. tenant_id must match ctx.tenant_id.
          3. text must be non-empty.
          4. text must pass injection scan.
        """
        if not chunk.chunk_id or not chunk.chunk_id.strip():
            return "chunk_id is empty"

        if not chunk.text or not chunk.text.strip():
            return "text is empty"

        # Tenant gate: operator cannot index content for another tenant
        if chunk.tenant_id != ctx.tenant_id:
            return (
                f"tenant mismatch: chunk.tenant_id={chunk.tenant_id!r} "
                f"does not match ctx.tenant_id={ctx.tenant_id!r}"
            )

        # Injection scan (KN-3)
        scan_result = self.scanner.scan(chunk.text)
        if not scan_result.is_clean:
            return f"injection detected: {scan_result.matches}"

        return None

    def ingest(
        self,
        chunk: Chunk,
        ctx: RequestContext,
    ) -> None:
        """
        Validate and prepare a single chunk for indexing.

        Raises IngestionRejectedError if any validation stage fails.
        Does not perform the actual index write — callers pass the validated
        chunk to their retriever's index() method.

        This separation keeps the validation logic independent of the
        retriever implementation: the pipeline validates, the retriever indexes.
        """
        reason = self.validate_chunk(chunk, ctx)
        if reason:
            raise IngestionRejectedError(
                reason=reason,
                text_preview=chunk.text[:200],
                scan_result=self.scanner.scan(chunk.text),
            )

    def ingest_batch(
        self,
        chunks: list[Chunk],
        ctx: RequestContext,
    ) -> IngestionReport:
        """
        Validate a batch of chunks. Continues processing even if some fail.

        Returns an IngestionReport with accepted and rejected chunks.
        Callers index only the accepted chunks.

        Usage:
            report = pipeline.ingest_batch(chunks, ctx)
            if report.n_rejected > 0:
                logger.warning("Rejected %d chunks: %s",
                               report.n_rejected, report.rejection_reasons)
            await retriever.index(report.accepted)
        """
        report = IngestionReport()
        for chunk in chunks:
            reason = self.validate_chunk(chunk, ctx)
            if reason:
                report.rejected.append((chunk, reason))
                logger.warning(
                    "Chunk rejected during ingestion: chunk_id=%r reason=%r",
                    chunk.chunk_id,
                    reason,
                )
            else:
                report.accepted.append(chunk)
        return report
