"""
rag_app/observability/otel.py
──────────────────────────────
OpenTelemetry exporter bridge: connects InMemoryTracer's spans to the
production observability stack.

In development and testing, InMemoryTracer stores spans in memory for
test assertions. In production, spans need to flow to an observability
backend — Datadog, Honeycomb, Grafana, or any OTEL-compatible collector.

This module provides two components:

  OTelSpanExporter   — converts InMemoryTracer's Span objects to OTEL-
                       format dictionaries suitable for transmission to any
                       OTEL collector endpoint.

  TracerAdapter      — wraps InMemoryTracer to add automatic export: when
                       a span closes, it is both recorded in memory (for test
                       assertions) and exported (for production monitoring).

The exporter is deliberately lightweight. It does not depend on the
opentelemetry-sdk package — that dependency chain is large and should
only be added when deploying to production. Instead, it produces plain
Python dicts that match the OTEL span data model, which can be serialised
to JSON and transmitted to any collector endpoint.

Chapter 17, Section 17.6.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


# ══════════════════════════════════════════════════════════════════════════════
# OTEL span format
# ══════════════════════════════════════════════════════════════════════════════


def span_to_otel_dict(span) -> dict:
    """
    Convert an InMemoryTracer Span to an OTEL-compatible dictionary.

    The output format follows the OTEL log data model:
    https://opentelemetry.io/docs/specs/otel/

    Fields:
        name:          Span name (e.g. "llm.generate").
        spanId:        Unique span identifier.
        startTime:     ISO 8601 UTC timestamp derived from start_time_ms.
        endTime:       ISO 8601 UTC timestamp derived from end_time_ms.
        durationMs:    Duration in milliseconds.
        status:        "ok" | "error" | "timeout".
        attributes:    The span's attribute dict.
        resource:      Static resource attributes added by the adapter.
    """
    # Convert monotonic ms to approximate wall-clock UTC
    # (In production, the tracer would record actual wall-clock times)
    import time
    epoch_offset = datetime.datetime.now(datetime.UTC).timestamp() - time.monotonic()

    def ms_to_iso(ms: float) -> str:
        ts = epoch_offset + ms / 1000.0
        return datetime.datetime.fromtimestamp(
            ts, datetime.UTC
        ).isoformat().replace("+00:00", "Z")

    return {
        "name": getattr(span, "name", ""),
        "spanId": getattr(span, "span_id", ""),
        "startTime": ms_to_iso(getattr(span, "start_time_ms", 0.0)),
        "endTime": ms_to_iso(getattr(span, "end_time_ms", 0.0)),
        "durationMs": getattr(span, "duration_ms", 0.0),
        "status": getattr(span, "status", "ok"),
        "attributes": dict(getattr(span, "attributes", {}) or {}),
    }


# ══════════════════════════════════════════════════════════════════════════════
# OTelSpanExporter
# ══════════════════════════════════════════════════════════════════════════════


class OTelSpanExporter:
    """
    Converts completed spans to OTEL dicts and delivers them to a sink.

    The sink is a callable that accepts a list of OTEL span dicts. In
    production, this would be:
      - An HTTP POST to an OTEL collector endpoint
      - A Datadog trace ingestor
      - A Honeycomb event writer

    In tests and local development, the sink can be a list.append, a
    file write, or a no-op.

    Usage:
        exported = []
        exporter = OTelSpanExporter(
            sink=exported.append,
            resource_attributes={"service.name": "rag-agent", "env": "prod"},
        )
        exporter.export([span1, span2, span3])
    """

    def __init__(
        self,
        sink: Callable[[dict], None],
        resource_attributes: Optional[dict[str, str]] = None,
    ) -> None:
        self.sink = sink
        self.resource_attributes = resource_attributes or {}

    def export(self, spans: list) -> None:
        """Export a list of Span objects to the configured sink."""
        for span in spans:
            otel_dict = span_to_otel_dict(span)
            otel_dict["resource"] = self.resource_attributes
            self.sink(otel_dict)

    def export_batch(self, batches: list[list]) -> None:
        """Export multiple requests' spans in one call."""
        for spans in batches:
            self.export(spans)


# ══════════════════════════════════════════════════════════════════════════════
# JSON line exporter — for file-based observability (log aggregators)
# ══════════════════════════════════════════════════════════════════════════════


class JsonlSpanExporter(OTelSpanExporter):
    """
    Writes OTEL span dicts as JSON lines to a file.

    Suitable for:
      - Local development logging
      - Lambda/serverless environments where stdout is the log sink
      - Environments where a log aggregator (Splunk, CloudWatch) ingests
        structured JSON from stdout or a file

    Usage:
        import sys
        exporter = JsonlSpanExporter(output=sys.stdout)
        exporter.export(spans)
    """

    def __init__(
        self,
        output,  # file-like object with .write()
        resource_attributes: Optional[dict[str, str]] = None,
    ) -> None:
        self._output = output

        def sink(otel_dict: dict) -> None:
            self._output.write(json.dumps(otel_dict) + "\n")
            if hasattr(self._output, "flush"):
                self._output.flush()

        super().__init__(sink=sink, resource_attributes=resource_attributes)
