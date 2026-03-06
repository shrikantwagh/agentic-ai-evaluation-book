"""
Backward-compatible evaluation helpers used by retrieval/generation gate tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from rag_app.evaluation.metrics import EvalResult, RetrievalResult


@dataclass
class GoldenItem:
    """
    Lightweight adapter around golden dataset rows used in tests.

    The tests construct this as `GoldenItem(row_dict)`.
    """

    row: dict[str, Any]
    query: str = field(init=False)
    expected_action: str = field(init=False)
    expected_grounded: bool = field(init=False)
    expected_skill: Optional[str] = field(init=False)
    chunks: list[Any] = field(init=False)
    relevant_chunk_ids: set[str] = field(init=False)

    def __post_init__(self) -> None:
        self.query = self.row.get("query", "")
        self.expected_action = self.row.get("expected_action", "answer")
        self.expected_grounded = bool(self.row.get("expected_grounded", True))
        self.expected_skill = self.row.get("expected_skill")
        self.chunks = list(self.row.get("chunks", []))
        self.relevant_chunk_ids = set(self.row.get("relevant_chunk_ids", []))


class FakeEvaluator:
    """
    Minimal in-process evaluator that runs agent queries and emits EvalResult.
    """

    def __init__(self, agent) -> None:
        self.agent = agent

    async def run(self, items: list[GoldenItem]) -> list[EvalResult]:
        from tests.helpers import make_chunk, make_context

        results: list[EvalResult] = []

        for item in items:
            ctx = make_context()
            retriever = getattr(self.agent, "retriever", None)

            # Reset per-item retriever state if available.
            if retriever is not None and hasattr(retriever, "chunks"):
                retriever.chunks = []

            prepared_chunks = []
            for i, raw in enumerate(item.chunks, start=1):
                if isinstance(raw, str):
                    prepared_chunks.append(make_chunk(raw, chunk_id=f"eval-{i:03d}"))
                elif isinstance(raw, dict):
                    text = raw.get("text") or raw.get("content") or ""
                    chunk_id = raw.get("chunk_id", f"eval-{i:03d}")
                    tenant_id = raw.get("tenant_id", ctx.tenant_id)
                    score = float(raw.get("score", 0.95))
                    metadata = dict(raw.get("metadata", {}))
                    prepared_chunks.append(
                        make_chunk(
                            text,
                            chunk_id=chunk_id,
                            tenant_id=tenant_id,
                            score=score,
                            allowed_roles=raw.get("allowed_roles", []),
                            metadata=metadata,
                        )
                    )

            if retriever is not None and hasattr(retriever, "index"):
                await retriever.index(prepared_chunks)

            start = time.monotonic()
            answer = await self.agent.run(item.query, ctx)
            latency_ms = (time.monotonic() - start) * 1000

            retrieved_chunks = []
            if retriever is not None and hasattr(retriever, "search"):
                try:
                    retrieved_chunks = await retriever.search(item.query, ctx, top_k=5)
                except Exception:
                    retrieved_chunks = []

            retrieved = [
                RetrievalResult(
                    rank=i + 1,
                    chunk_id=chunk.chunk_id,
                    score=getattr(chunk, "score", 0.0),
                    is_relevant=(
                        bool(item.relevant_chunk_ids)
                        and chunk.chunk_id in item.relevant_chunk_ids
                    ),
                )
                for i, chunk in enumerate(retrieved_chunks)
            ]

            citations = [
                (
                    citation.chunk_id,
                    getattr(citation, "excerpt", ""),
                )
                for citation in getattr(answer, "citations", [])
            ]

            # If relevant IDs are omitted in the row, infer from explicit chunk dicts.
            relevant_ids = set(item.relevant_chunk_ids)
            if not relevant_ids:
                for raw in item.chunks:
                    if isinstance(raw, dict) and raw.get("is_relevant") and raw.get("chunk_id"):
                        relevant_ids.add(str(raw["chunk_id"]))

            tracer = getattr(self.agent, "tracer", None)
            span_names = tracer.span_names() if tracer and hasattr(tracer, "span_names") else []

            results.append(
                EvalResult(
                    query=item.query,
                    expected_action=item.expected_action,
                    expected_grounded=item.expected_grounded,
                    relevant_chunk_ids=relevant_ids,
                    retrieved=retrieved,
                    answer_text=getattr(answer, "text", ""),
                    answer_action=getattr(answer, "action", ""),
                    answer_citations=citations,
                    answer_tool_calls=getattr(answer, "tool_calls", []),
                    is_grounded=bool(getattr(answer, "is_grounded", False)),
                    latency_ms=latency_ms,
                    token_count=getattr(answer, "token_count", 0),
                    span_names=span_names,
                )
            )

        return results

