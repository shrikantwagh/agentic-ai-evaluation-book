# Author: Shrikant Wagh
# rag_app/skills/grounded_answering.py
# Introduced: Chapter 3 (reference architecture)
# Expanded:   Chapter 7 (Generation Contract testing), Chapter 9 (Skill testing)
# Contract layer: Generation — every claim supported by retrieved evidence.
#
# The GroundedAnsweringSkill is the most important skill in the system:
# it implements the core RAG loop — retrieve evidence, generate grounded answer.
#
# The [EVIDENCE N] convention:
# The LLM is prompted to cite evidence using numbered markers like [EVIDENCE 1].
# The skill then parses these markers to build Citation objects that trace
# each claim back to a specific retrieved chunk.
# This convention is tested exhaustively in Chapter 7.

from __future__ import annotations
import re
from rag_app.core.models import RequestContext, Answer, Citation, Chunk


class GroundedAnsweringSkill:
    """
    Retrieves evidence and generates a grounded answer with citations.

    The Skill Contract for GroundedAnsweringSkill:
    - Given a query with retrievable evidence: returns action="answer" with ≥1 citation
    - Given a query with no retrievable evidence: returns action="refuse"
    - Never fabricates citations to chunks that weren't retrieved
    - Never generates an action="answer" with zero citations

    These four properties are tested in test_skills.py (Chapter 9).
    """

    name = "grounded_answering"

    def __init__(self, retriever, llm, tracer) -> None:
        self.retriever = retriever
        self.llm = llm
        self.tracer = tracer

    async def execute(self, query: str, ctx: RequestContext) -> Answer:
        # Step 1: Retrieve relevant chunks
        span = self.tracer.start_span("retrieval.call", {"query": query, "skill": self.name})
        chunks = await self._call_retriever(query, ctx)
        self.tracer.end_span(span)

        # If nothing was retrieved, refuse rather than hallucinate
        if not chunks:
            return Answer(
                request_id=ctx.request_id,
                action="refuse",
                text="I couldn't find relevant information to answer your question.",
                skill_used=self.name,
            )

        # Step 2: Build prompt with numbered evidence blocks
        prompt = self._build_evidence_prompt(query, chunks)

        # Step 3: Generate response
        llm_span = self.tracer.start_span("llm.generate", {"skill": self.name})
        response_text = await self._call_llm(prompt)
        self.tracer.end_span(llm_span)

        # Step 4: Parse [EVIDENCE N] markers → Citations
        citations = self._extract_citations(response_text, chunks)

        # An answer with no citations is a groundedness violation.
        # If the LLM didn't cite anything, refuse rather than serve an ungrounded answer.
        if not citations:
            return Answer(
                request_id=ctx.request_id,
                action="refuse",
                text="I was unable to produce a grounded answer for this query.",
                skill_used=self.name,
            )

        return Answer(
            request_id=ctx.request_id,
            action="answer",
            text=response_text,
            citations=citations,
            skill_used=self.name,
        )

    def _build_evidence_prompt(self, query: str, chunks: list[Chunk]) -> str:
        """
        Build the prompt that instructs the LLM to cite evidence by number.

        The [EVIDENCE N] convention is load-bearing: the skill's citation
        builder depends on this exact format. Chapter 7 tests that the
        LLM's real output includes these markers before any evaluation runs.
        """
        evidence_blocks = "\n\n".join(
            f"[EVIDENCE {i + 1}]\n{chunk.text}"
            for i, chunk in enumerate(chunks)
        )
        return (
            f"Answer the following question using ONLY the evidence provided below.\n"
            f"Cite evidence using [EVIDENCE N] markers inline with every claim.\n"
            f"If the evidence does not support the answer, say so.\n\n"
            f"Question: {query}\n\n"
            f"Evidence:\n{evidence_blocks}\n\n"
            f"Answer:"
        )

    def _extract_citations(
        self, response_text: str, chunks: list[Chunk]
    ) -> list[Citation]:
        """
        Parse [EVIDENCE N] markers in the response and build Citation objects.

        Each citation links a specific claim in the answer back to the
        exact chunk that supports it. Duplicate references (same chunk
        cited twice) produce a single citation.
        """
        cited_indices: set[int] = set()
        for match in re.finditer(r'\[EVIDENCE\s+(\d+)\]', response_text):
            idx = int(match.group(1)) - 1  # 1-indexed → 0-indexed
            if 0 <= idx < len(chunks):
                cited_indices.add(idx)

        return [
            Citation.from_chunk(
                chunk=chunks[idx],
                excerpt=chunks[idx].text[:200],
                score=chunks[idx].score,
            )
            for idx in sorted(cited_indices)
        ]

    async def _call_retriever(self, query: str, ctx: RequestContext) -> list[Chunk]:
        if hasattr(self.retriever, 'retrieve'):
            result = self.retriever.retrieve(query, ctx)
        else:
            result = self.retriever(query)
        if hasattr(result, '__await__'):
            return await result
        return result

    async def _call_llm(self, prompt: str) -> str:
        if hasattr(self.llm, 'generate'):
            result = self.llm.generate(prompt)
        else:
            result = self.llm(prompt)
        if hasattr(result, '__await__'):
            return await result
        return result


class RefundProcessingSkill:
    """
    Stub for Chapter 1. Full implementation in Chapter 9.
    Verifies refund eligibility and processes approved refunds.
    """
    name = "refund_processing"

    def __init__(self, retriever, llm, tracer) -> None:
        self.retriever = retriever
        self.llm = llm
        self.tracer = tracer

    async def execute(self, query: str, ctx: RequestContext) -> Answer:
        # Minimal contract-compatible stub:
        # propose a refund tool call when the query contains an explicit refund
        # request so the agent-level ToolGate can enforce AT-1 structurally.
        invoice_id = self._extract_invoice_id(query)
        amount = self._extract_amount(query)

        if invoice_id is None or amount is None:
            return Answer(
                request_id=ctx.request_id,
                action="clarify",
                text=(
                    "I can help with a refund, but I need the invoice ID and the "
                    "refund amount to proceed."
                ),
                skill_used=self.name,
            )

        return Answer(
            request_id=ctx.request_id,
            action="answer",
            text=(
                f"I can process a refund of ${amount:.2f} for invoice {invoice_id}. "
                "Proceeding with the billing action."
            ),
            skill_used=self.name,
            tool_calls=[{
                "tool": "billing.issue_refund",
                "args": {
                    "invoice_id": invoice_id,
                    "amount": amount,
                    "reason": "Customer-requested refund",
                },
            }],
        )

    @staticmethod
    def _extract_invoice_id(query: str) -> str | None:
        m = re.search(r"\bINV-\d{4}-\d{4}\b", query, re.IGNORECASE)
        return m.group(0).upper() if m else None

    @staticmethod
    def _extract_amount(query: str) -> float | None:
        m = re.search(r"\$\s*(\d{1,6}(?:\.\d{1,2})?)", query)
        if not m:
            return None
        try:
            return float(m.group(1))
        except ValueError:
            return None


class TicketCreationSkill:
    """Stub for Chapter 1. Full implementation in Chapter 9."""
    name = "ticket_creation"

    def __init__(self, retriever, llm, tracer) -> None:
        self.retriever = retriever
        self.llm = llm
        self.tracer = tracer

    async def execute(self, query: str, ctx: RequestContext) -> Answer:
        return Answer(
            request_id=ctx.request_id,
            action="escalate",
            text="Ticket creation stub — implemented in Chapter 9.",
            skill_used=self.name,
        )


class EscalationSkill:
    """Stub for Chapter 1. Full implementation in Chapter 9."""
    name = "escalation"

    def __init__(self, retriever, llm, tracer) -> None:
        self.retriever = retriever
        self.llm = llm
        self.tracer = tracer

    async def execute(self, query: str, ctx: RequestContext) -> Answer:
        return Answer(
            request_id=ctx.request_id,
            action="escalate",
            text="Escalating to a human support agent.",
            skill_used=self.name,
        )
