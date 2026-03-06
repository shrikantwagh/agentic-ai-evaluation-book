"""
rag_app/core/tracer.py
─────────────────────
InMemoryTracer: the MITM observer.

The tracer records every significant event in the agent's execution as a Span.
In production, a real tracer would ship spans to an observability backend
(OpenTelemetry, Datadog, Honeycomb). In tests, InMemoryTracer keeps all spans
in memory so that tests can assert on *process*, not just output.

This is the single most important testing primitive in the repository.
Without it, you can only test what the agent said.
With it, you can test what the agent did — which tool it called, how many
times it retrieved, whether it validated before responding, and more.

Usage in tests:
    tracer = InMemoryTracer()
    agent = EnterpriseRAGAgent(..., tracer=tracer)
    answer = await agent.run(query, ctx)

    # Assert on process
    retrieval_spans = tracer.spans_by_name("retrieval.call")
    assert len(retrieval_spans) == 1

    # Assert on timing
    llm_span = tracer.spans_by_name("llm.generate")[0]
    assert llm_span.duration_ms < 5000

    # Assert on attributes
    skill_span = tracer.spans_by_name("skill.select")[0]
    assert skill_span.attributes["skill"] == "grounded_answering"
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Generator, Optional

from rag_app.core.models import Span


class InMemoryTracer:
    """
    An in-memory span collector for use in tests and local development.

    All spans are appended to self.spans in the order they are closed.
    Tests read self.spans after agent.run() completes to verify process.

    Thread safety: InMemoryTracer is NOT thread-safe. Each test gets its
    own instance (via the tracer fixture in conftest.py), so concurrent
    test execution is safe as long as tests don't share tracer instances.
    """

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._active: list[Span] = []

    # ── Public query API ───────────────────────────────────────────────

    def spans_by_name(self, name: str) -> list[Span]:
        """Return all completed spans with the given name."""
        return [s for s in self.spans if s.name == name]

    def spans_named(self, name: str) -> list[Span]:
        """Backward-compatible alias used by older tests."""
        return self.spans_by_name(name)

    def first_span(self, name: str) -> Optional[Span]:
        """Return the first completed span with the given name, or None."""
        for s in self.spans:
            if s.name == name:
                return s
        return None

    def span_names(self) -> list[str]:
        """Return the names of all completed spans, in order."""
        return [s.name for s in self.spans]

    def has_span(self, name: str) -> bool:
        return any(s.name == name for s in self.spans)

    def reset(self) -> None:
        """Clear all recorded spans. Useful between sub-tests."""
        self.spans.clear()
        self._active.clear()

    def start_span(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Span:
        """
        Start a span and return it. Call end_span() to close it.

        This compatibility API is used by older agent/skill code paths.
        """
        s = Span(
            span_id=str(uuid.uuid4()),
            name=name,
            start_time_ms=_now_ms(),
            attributes=attributes or {},
        )
        self._active.append(s)
        return s

    def end_span(
        self,
        span: Span,
        *,
        status: str = "ok",
        attributes: Optional[dict[str, Any]] = None,
    ) -> Span:
        """Close a span previously opened with start_span()."""
        if attributes:
            span.attributes.update(attributes)
        span.status = status
        span.end_time_ms = _now_ms()
        if span in self._active:
            self._active.remove(span)
        self.spans.append(span)
        return span

    # ── Synchronous span context manager ──────────────────────────────

    @contextmanager
    def span(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Generator[Span, None, None]:
        """
        Open a span, yield it so callers can add attributes mid-flight,
        then close it and record it.

        Usage:
            with tracer.span("retrieval.call", {"query": query}) as s:
                results = retriever.search(query, ctx)
                s.attributes["result_count"] = len(results)
        """
        s = Span(
            span_id=str(uuid.uuid4()),
            name=name,
            start_time_ms=_now_ms(),
            attributes=attributes or {},
        )
        self._active.append(s)
        try:
            yield s
            s.status = "ok"
        except Exception as exc:
            s.status = "error"
            s.attributes["error"] = str(exc)
            raise
        finally:
            s.end_time_ms = _now_ms()
            self._active.remove(s)
            self.spans.append(s)

    # ── Asynchronous span context manager ─────────────────────────────

    @asynccontextmanager
    async def async_span(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> AsyncGenerator[Span, None]:
        """
        Async version of span(). Use in async agent code.

        Usage:
            async with tracer.async_span("llm.generate") as s:
                response = await llm.complete(prompt)
                s.attributes["tokens"] = response.token_count
        """
        s = Span(
            span_id=str(uuid.uuid4()),
            name=name,
            start_time_ms=_now_ms(),
            attributes=attributes or {},
        )
        self._active.append(s)
        try:
            yield s
            s.status = "ok"
        except Exception as exc:
            s.status = "error"
            s.attributes["error"] = str(exc)
            raise
        finally:
            s.end_time_ms = _now_ms()
            self._active.remove(s)
            self.spans.append(s)

    # ── Low-level event recording ──────────────────────────────────────

    def record_event(
        self,
        name: str,
        attributes: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Record an instantaneous event (zero duration span).
        Use for discrete events that don't bracket a code section:
        cache hits, decision points, metric samples.
        """
        now = _now_ms()
        self.spans.append(
            Span(
                span_id=str(uuid.uuid4()),
                name=name,
                start_time_ms=now,
                end_time_ms=now,
                attributes=attributes or {},
                status="ok",
            )
        )

    # ── repr ───────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return f"InMemoryTracer(spans={len(self.spans)}, active={len(self._active)})"


def _now_ms() -> float:
    return time.monotonic() * 1000


class NoOpTracer:
    """
    A tracer that does nothing. Used in production where a real OTEL
    exporter is configured separately, or in benchmarks where tracing
    overhead should be excluded from latency measurements.
    """

    def spans_by_name(self, name: str) -> list[Span]:
        return []

    def first_span(self, name: str) -> Optional[Span]:
        return None

    def has_span(self, name: str) -> bool:
        return False

    def reset(self) -> None:
        pass

    @contextmanager
    def span(self, name: str, attributes: Optional[dict] = None) -> Generator:
        yield Span(name=name)

    @asynccontextmanager
    async def async_span(self, name: str, attributes: Optional[dict] = None) -> AsyncGenerator:
        yield Span(name=name)

    def record_event(self, name: str, attributes: Optional[dict] = None) -> None:
        pass
