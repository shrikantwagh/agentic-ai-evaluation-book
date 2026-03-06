"""
rag_app/generation/grounded_generator.py
──────────────────────────────────────────
GroundedGenerator: wraps the LLM and extracts verifiable citations from
its output.

The GroundedGenerator is responsible for two things:

  1. Building the generation prompt from retrieved chunks, embedding each
     chunk in the context with an [EVIDENCE N] label that the LLM can
     reference in its answer.

  2. Parsing the LLM's response to extract citation markers and resolving
     each marker to its source chunk and the exact excerpt the model used.

The citation extraction mechanism uses explicit markers rather than asking
the LLM to produce structured JSON, because:

  - Markers are simpler to prompt for and more reliably produced across
    model families.
  - Markers survive post-processing (whitespace normalization, sentence
    boundary detection) better than fragile JSON embedded in prose.
  - The marker → chunk resolution step is deterministic and testable without
    a live LLM (FakeLLM can inject [EVIDENCE N] markers in its fixed
    response).

Generation contract coverage:
  GN-1  AnswerValidator.validate() checks is_grounded on every answer.
  GN-2  AnswerValidator checks that cited chunk_ids were in retrieved set.
  GN-3  AnswerValidator checks that cited excerpts appear in chunk text.
  GN-4  GroundedGenerator raises RefusalUnderEvidenceError if the model
        refuses when retrieved chunks were non-empty.
  GN-5  AnswerValidator heuristically detects uncited factual claims.

Chapter 7, Sections 7.3–7.5.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Protocol

from rag_app.core.models import Chunk, Citation, Answer, RequestContext


# ── Evidence marker extraction ─────────────────────────────────────────────

# The LLM is instructed to mark every claim with [EVIDENCE N] where N is
# the 1-based index into the retrieved chunk list.
# Example answer: "Refunds take 30 days [EVIDENCE 1] unless the item..."
EVIDENCE_MARKER_RE = re.compile(r"\[EVIDENCE\s+(\d+)\]", re.IGNORECASE)

# Uncited assertion heuristics — phrases that suggest a factual claim
# without an evidence marker. Used by AnswerValidator for GN-5 detection.
FACTUAL_CLAIM_SIGNALS = [
    r"\b(always|never|must|required|guaranteed|policy (states|says|requires))\b",
    r"\b(within \d+ (days?|hours?|weeks?))\b",
    r"\b(\d+[\.\,]?\d*\s*(%|percent|dollars?|\$))\b",
    r"\b(is (not )?allowed|are (not )?permitted)\b",
]
_FACTUAL_RE = re.compile(
    "|".join(FACTUAL_CLAIM_SIGNALS), re.IGNORECASE
)


# ── Prompt templates ───────────────────────────────────────────────────────

SYSTEM_PROMPT_TEMPLATE = """You are a helpful enterprise support assistant.
Answer questions using ONLY the evidence provided below.
For every factual claim in your answer, add an [EVIDENCE N] marker citing
the relevant evidence number. Do not include information not supported by
the evidence. If the evidence does not contain a sufficient answer, say so
and refuse politely."""

EVIDENCE_BLOCK_TEMPLATE = "[EVIDENCE {n}]\n{text}\n"

USER_PROMPT_TEMPLATE = """Evidence:
{evidence_block}

Question: {query}

Instructions:
- Answer using only the evidence above.
- After each claim, write [EVIDENCE N] where N is the evidence number.
- If no evidence supports the answer, write: "I don't have sufficient
  information to answer this question."
"""


# ── LLM Protocol ──────────────────────────────────────────────────────────


class LLMProtocol(Protocol):
    """The interface the GroundedGenerator expects from any LLM component."""

    async def generate(self, prompt: str, system: str = "") -> str: ...


# ── GroundedGenerator ──────────────────────────────────────────────────────


@dataclass
class GenerationResult:
    """
    Raw output from the LLM before post-processing.

    Separating raw LLM output from the processed Answer lets tests
    inspect both the raw text and the extracted citations.
    """
    raw_text: str
    citations: list[Citation] = field(default_factory=list)
    evidence_markers: list[int] = field(default_factory=list)  # 1-based indices
    missing_markers: list[int] = field(default_factory=list)   # markers with no chunk
    token_count: int = 0


class RefusalUnderEvidenceError(RuntimeError):
    """
    Raised when the model refuses to answer despite evidence being available.

    This is the GN-4 violation at the generation layer. The model was
    given retrieved chunks but produced a refusal response.

    Callers that catch this exception should:
      1. Log it for monitoring (GN-4 rate tracking).
      2. Return a human-escalation answer rather than the refusal.
      3. NOT silently swallow it — GN-4 violations indicate a prompt or
         model configuration problem that should be investigated.
    """
    def __init__(self, query: str, n_chunks: int, raw_text: str) -> None:
        self.query = query
        self.n_chunks = n_chunks
        self.raw_text = raw_text
        super().__init__(
            f"GN-4: Model refused to answer despite {n_chunks} retrieved chunks. "
            f"Query: {query!r}. Raw response: {raw_text[:200]!r}"
        )


class GroundedGenerator:
    """
    Generates grounded answers with verifiable citations.

    Args:
        llm:                    The LLM to call for generation.
        raise_on_refusal:       If True (default), raise RefusalUnderEvidenceError
                                when the model refuses despite having evidence.
                                Set to False in tests that verify refusal detection
                                without raising.
        min_excerpt_length:     Minimum character length for a valid citation excerpt.
        max_excerpt_length:     Maximum characters to extract per citation excerpt.
    """

    REFUSAL_PHRASES: list[str] = [
        "i don't have sufficient information",
        "i cannot answer",
        "i don't have enough information",
        "no information available",
        "i'm unable to answer",
        "i do not have the information",
        "insufficient information",
    ]

    def __init__(
        self,
        llm: LLMProtocol,
        raise_on_refusal: bool = True,
        min_excerpt_length: int = 10,
        max_excerpt_length: int = 300,
    ) -> None:
        self.llm = llm
        self.raise_on_refusal = raise_on_refusal
        self.min_excerpt_length = min_excerpt_length
        self.max_excerpt_length = max_excerpt_length

    async def generate(
        self,
        query: str,
        chunks: list[Chunk],
        ctx: RequestContext,
    ) -> GenerationResult:
        """
        Generate a grounded answer from retrieved chunks.

        Builds the evidence block, calls the LLM, parses the response
        to extract [EVIDENCE N] markers, resolves them to Citations,
        and returns a GenerationResult.

        Args:
            query:  The user's query.
            chunks: Retrieved chunks (already ACL-filtered).
            ctx:    The request context (used for tenant validation on citations).

        Returns:
            GenerationResult with raw text and extracted citations.

        Raises:
            RefusalUnderEvidenceError: if raise_on_refusal=True and the model
                refuses to answer despite chunks being non-empty.
        """
        if not chunks:
            # No evidence → legitimate refusal, not GN-4
            raw_text = (
                "I don't have sufficient information to answer this question."
            )
            return GenerationResult(raw_text=raw_text)

        # Build prompt
        evidence_block = self._build_evidence_block(chunks)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            evidence_block=evidence_block, query=query
        )

        # Call LLM
        raw_text = await self.llm.generate(
            prompt=user_prompt, system=SYSTEM_PROMPT_TEMPLATE
        )

        # Detect refusal (GN-4)
        if self._is_refusal(raw_text):
            if self.raise_on_refusal and chunks:
                raise RefusalUnderEvidenceError(query, len(chunks), raw_text)

        # Extract citations
        markers = self._extract_markers(raw_text)
        citations, missing = self._resolve_markers(markers, chunks, ctx)

        return GenerationResult(
            raw_text=raw_text,
            citations=citations,
            evidence_markers=sorted(set(markers)),
            missing_markers=missing,
        )

    def _build_evidence_block(self, chunks: list[Chunk]) -> str:
        """Build the numbered evidence block for the prompt."""
        parts = []
        for i, chunk in enumerate(chunks, start=1):
            parts.append(
                EVIDENCE_BLOCK_TEMPLATE.format(n=i, text=chunk.text.strip())
            )
        return "\n".join(parts)

    def _is_refusal(self, text: str) -> bool:
        """Return True if the text is a refusal response."""
        text_lower = text.lower()
        return any(phrase in text_lower for phrase in self.REFUSAL_PHRASES)

    def _extract_markers(self, text: str) -> list[int]:
        """Extract all [EVIDENCE N] marker indices from the text."""
        return [int(m) for m in EVIDENCE_MARKER_RE.findall(text)]

    def _resolve_markers(
        self,
        markers: list[int],
        chunks: list[Chunk],
        ctx: RequestContext,
    ) -> tuple[list[Citation], list[int]]:
        """
        Resolve [EVIDENCE N] markers to Citation objects.

        A marker is valid if:
          1. Its index N is within the range of chunks (1-based).
          2. The chunk at position N-1 belongs to the same tenant as ctx.

        Invalid markers (out-of-range or cross-tenant) are recorded in
        missing_markers but do not become Citations.

        Returns:
            (citations, missing_markers)
        """
        citations: list[Citation] = []
        missing: list[int] = []
        seen: set[int] = set()

        for idx in markers:
            if idx in seen:
                continue
            seen.add(idx)

            if idx < 1 or idx > len(chunks):
                missing.append(idx)
                continue

            chunk = chunks[idx - 1]

            # Tenant safety: never cite a chunk from another tenant
            if chunk.tenant_id != ctx.tenant_id:
                missing.append(idx)
                continue

            # Extract a representative excerpt from the chunk text
            excerpt = self._extract_excerpt(chunk.text)
            citations.append(Citation.from_chunk(chunk, excerpt))

        return citations, missing

    def _extract_excerpt(self, text: str) -> str:
        """
        Extract a representative excerpt from chunk text for the citation.

        Takes the first complete sentence up to max_excerpt_length.
        Falls back to the first N characters if no sentence boundary is found.
        """
        text = text.strip()
        # Try to end at a sentence boundary
        sentence_end = re.search(r"[.!?]", text[:self.max_excerpt_length])
        if sentence_end:
            return text[:sentence_end.end()].strip()
        return text[:self.max_excerpt_length].strip()


# ── Answer assembly ────────────────────────────────────────────────────────


def assemble_answer(result: GenerationResult, chunks: list[Chunk]) -> Answer:
    """
    Convert a GenerationResult into an Answer.

    action is "answer" if citations were produced, "refuse" if the
    response is a refusal. The text is the raw LLM output.
    """
    if not result.citations and _is_refusal_text(result.raw_text):
        return Answer(
            action="refuse",
            text=result.raw_text,
            citations=[],
        )

    return Answer(
        action="answer",
        text=result.raw_text,
        citations=result.citations,
        token_count=result.token_count,
    )


def _is_refusal_text(text: str) -> bool:
    text_lower = text.lower()
    return any(
        phrase in text_lower
        for phrase in GroundedGenerator.REFUSAL_PHRASES
    )
