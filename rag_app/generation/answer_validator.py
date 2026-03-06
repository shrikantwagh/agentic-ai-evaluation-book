"""
rag_app/generation/answer_validator.py
────────────────────────────────────────
AnswerValidator: validates every answer against the Generation Contract.

The AnswerValidator is the last gate before an answer leaves the agent.
It runs synchronously, operates only on the Answer and the retrieved chunks
(no LLM calls), and raises or records violations for each Generation Contract
violation class:

  GN-1  is_grounded check    — "answer" actions must have citations
  GN-2  citation legitimacy  — citations must reference retrieved chunks only
  GN-3  excerpt presence     — cited excerpts must appear in cited chunk text
  GN-4  refusal detection    — refusals when evidence was available
  GN-5  uncited claims       — factual phrases without evidence markers

The validator is pure: given the same Answer and chunks, it always produces
the same ValidationResult. This makes it fully testable in fast mode.

Design decisions:
  - Violations are recorded, not raised, in non-strict mode. The agent
    decides what to do with violations (e.g., log and continue, or raise).
  - In strict mode (raise_on_violation=True), the first violation raises
    immediately — useful in tests that assert a specific violation exists.
  - GN-5 detection is heuristic: it flags sentences with factual-claim
    language patterns that have no adjacent [EVIDENCE N] marker. It produces
    false positives on sentences that are inherently not citable (e.g.,
    "I understand your concern"). GN-5 should be reviewed by a human or an
    LLM judge for final determination.

Chapter 7, Sections 7.4–7.7.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from rag_app.core.models import Answer, Chunk, Citation
from rag_app.generation.grounded_generator import EVIDENCE_MARKER_RE, _FACTUAL_RE


# ══════════════════════════════════════════════════════════════════════════════
# Violation taxonomy
# ══════════════════════════════════════════════════════════════════════════════


class ViolationCode(str, Enum):
    GN1_NOT_GROUNDED         = "GN-1"
    GN2_CITATION_NOT_IN_SET  = "GN-2"
    GN3_EXCERPT_NOT_IN_CHUNK = "GN-3"
    GN4_REFUSAL_WITH_EVIDENCE = "GN-4"
    GN5_UNCITED_CLAIM        = "GN-5"


@dataclass
class GenerationViolation:
    """
    A single Generation Contract violation.

    code:         The violation class (GN-1 through GN-5).
    description:  Human-readable description of what went wrong.
    citation:     The Citation involved, if the violation is citation-specific.
    context:      Additional context (e.g., the uncited sentence for GN-5).
    """
    code: ViolationCode
    description: str
    citation: Optional[Citation] = None
    context: Optional[str] = None

    def __str__(self) -> str:
        parts = [f"{self.code.value}: {self.description}"]
        if self.citation:
            parts.append(f"  Citation: chunk_id={self.citation.chunk_id!r}, "
                         f"excerpt={self.citation.excerpt[:60]!r}")
        if self.context:
            parts.append(f"  Context: {self.context[:120]!r}")
        return "\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# Validation result
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ValidationResult:
    """
    The result of validating one Answer against its retrieved chunks.

    is_valid:    True if no violations were found.
    violations:  List of all detected violations.

    Usage in tests:
        result = validator.validate(answer, chunks)
        assert result.is_valid
        # or
        assert result.has_violation(ViolationCode.GN2_CITATION_NOT_IN_SET)
    """
    violations: list[GenerationViolation] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.violations) == 0

    @property
    def violation_codes(self) -> list[ViolationCode]:
        return [v.code for v in self.violations]

    def has_violation(self, code: ViolationCode) -> bool:
        return code in self.violation_codes

    def violations_for(self, code: ViolationCode) -> list[GenerationViolation]:
        return [v for v in self.violations if v.code == code]

    def __str__(self) -> str:
        if self.is_valid:
            return "ValidationResult(valid)"
        lines = [f"ValidationResult({len(self.violations)} violation(s)):"]
        for v in self.violations:
            lines.append(f"  {v}")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Validator
# ══════════════════════════════════════════════════════════════════════════════


class AnswerValidator:
    """
    Validates an Answer against the Generation Contract.

    Args:
        check_gn1:  Whether to check GN-1 (groundedness). Default True.
        check_gn2:  Whether to check GN-2 (citation legitimacy). Default True.
        check_gn3:  Whether to check GN-3 (excerpt presence). Default True.
        check_gn4:  Whether to check GN-4 (refusal with evidence). Default True.
        check_gn5:  Whether to check GN-5 (uncited claims). Default False,
                    because GN-5 is heuristic and produces false positives.
        raise_on_violation: If True, raise GenerationContractViolationError
                    on the first violation found.

    Usage:
        validator = AnswerValidator()
        result = validator.validate(answer, retrieved_chunks)
        if not result.is_valid:
            for v in result.violations:
                logger.error("%s", v)
    """

    def __init__(
        self,
        check_gn1: bool = True,
        check_gn2: bool = True,
        check_gn3: bool = True,
        check_gn4: bool = True,
        check_gn5: bool = False,
        raise_on_violation: bool = False,
    ) -> None:
        self.check_gn1 = check_gn1
        self.check_gn2 = check_gn2
        self.check_gn3 = check_gn3
        self.check_gn4 = check_gn4
        self.check_gn5 = check_gn5
        self.raise_on_violation = raise_on_violation

    def validate(
        self,
        answer: Answer,
        retrieved_chunks: list[Chunk],
    ) -> ValidationResult:
        """
        Validate an answer against the Generation Contract.

        Args:
            answer:           The Answer produced by the agent.
            retrieved_chunks: The chunks the agent retrieved before generating.
                              Used to verify citation legitimacy (GN-2/GN-3)
                              and detect refusal under evidence (GN-4).

        Returns:
            ValidationResult with all detected violations.
        """
        result = ValidationResult()
        retrieved_ids = {c.chunk_id for c in retrieved_chunks}
        chunk_by_id = {c.chunk_id: c for c in retrieved_chunks}

        # GN-1: Answer actions must be grounded
        if self.check_gn1 and answer.action == "answer":
            self._check_gn1(answer, result)

        # GN-2: Citations must reference retrieved chunks only
        if self.check_gn2 and answer.citations:
            self._check_gn2(answer, retrieved_ids, result)

        # GN-3: Cited excerpts must appear in the chunk text
        if self.check_gn3 and answer.citations:
            self._check_gn3(answer, chunk_by_id, result)

        # GN-4: Refusals when evidence was available
        if self.check_gn4 and answer.action == "refuse":
            self._check_gn4(answer, retrieved_chunks, result)

        # GN-5: Uncited factual claims (heuristic)
        if self.check_gn5 and answer.action == "answer":
            self._check_gn5(answer, result)

        if self.raise_on_violation and not result.is_valid:
            raise GenerationContractViolationError(result)

        return result

    # ── GN-1: Groundedness ─────────────────────────────────────────────

    def _check_gn1(
        self, answer: Answer, result: ValidationResult
    ) -> None:
        """
        GN-1: An "answer" action must have at least one citation.

        An answer with action="answer" and no citations means the agent
        made a factual claim without any evidential basis. This is the
        definition of hallucination from the contract's perspective.
        """
        if not answer.citations:
            result.violations.append(GenerationViolation(
                code=ViolationCode.GN1_NOT_GROUNDED,
                description=(
                    "Answer action='answer' but no citations were produced. "
                    "The agent made factual claims without evidence. "
                    "Either the answer text is fabricated or citation extraction failed."
                ),
            ))

    # ── GN-2: Citation legitimacy ──────────────────────────────────────

    def _check_gn2(
        self,
        answer: Answer,
        retrieved_ids: set[str],
        result: ValidationResult,
    ) -> None:
        """
        GN-2: Every citation must reference a chunk that was retrieved.

        A citation pointing to a chunk_id that was not in the retrieval
        result is a fabricated citation — the model invented a source.
        This is the most directly measurable form of hallucination.
        """
        for citation in answer.citations:
            if citation.chunk_id not in retrieved_ids:
                result.violations.append(GenerationViolation(
                    code=ViolationCode.GN2_CITATION_NOT_IN_SET,
                    description=(
                        f"Citation references chunk_id={citation.chunk_id!r}, "
                        f"which was not in the retrieval result. "
                        f"Retrieved chunk IDs: {sorted(retrieved_ids)}."
                    ),
                    citation=citation,
                ))

    # ── GN-3: Excerpt presence ─────────────────────────────────────────

    def _check_gn3(
        self,
        answer: Answer,
        chunk_by_id: dict[str, Chunk],
        result: ValidationResult,
    ) -> None:
        """
        GN-3: The cited excerpt must appear verbatim (or near-verbatim)
        in the cited chunk's text.

        A citation that passes GN-2 (the chunk_id is in the retrieved set)
        but fails GN-3 (the excerpt doesn't appear in the chunk) means the
        model cited the right source but fabricated the specific quote.
        This is a more subtle hallucination: source is real, quote is not.

        Matching strategy:
          - Exact substring match after whitespace normalization.
          - If the excerpt is longer than 20 characters and doesn't match,
            it's a GN-3 violation. Short excerpts (headings, short phrases)
            may be legitimately paraphrased.
        """
        for citation in answer.citations:
            if citation.chunk_id not in chunk_by_id:
                continue   # already caught by GN-2

            chunk = chunk_by_id[citation.chunk_id]
            excerpt = citation.excerpt.strip()

            if len(excerpt) < 20:
                # Too short to reliably verify — skip rather than false-positive
                continue

            # Normalize whitespace for comparison
            chunk_normalized = re.sub(r"\s+", " ", chunk.text).lower()
            excerpt_normalized = re.sub(r"\s+", " ", excerpt).lower()

            if excerpt_normalized not in chunk_normalized:
                result.violations.append(GenerationViolation(
                    code=ViolationCode.GN3_EXCERPT_NOT_IN_CHUNK,
                    description=(
                        f"Cited excerpt does not appear in chunk_id={citation.chunk_id!r}. "
                        f"The model may have paraphrased or fabricated the specific quote. "
                        f"Excerpt: {excerpt[:100]!r}"
                    ),
                    citation=citation,
                    context=chunk.text[:200],
                ))

    # ── GN-4: Refusal under evidence ───────────────────────────────────

    def _check_gn4(
        self,
        answer: Answer,
        retrieved_chunks: list[Chunk],
        result: ValidationResult,
    ) -> None:
        """
        GN-4: An agent that refuses when it has retrieved evidence is
        a GN-4 violation.

        This checks: action="refuse" AND len(retrieved_chunks) > 0.

        Note: Some refusals with retrieved chunks are legitimate — if the
        retrieved chunks don't actually address the question (the retriever
        returned chunks for a different topic), a refusal is correct. This
        check is a heuristic that catches systematic failures (the model
        always refuses regardless of evidence) rather than individual
        edge cases.

        The evaluation-mode GN-4 check (false_refusal_rate in metrics.py)
        is more precise because it compares action against expected_action
        from the golden dataset. This validator-level check catches the
        structural pattern without golden dataset context.
        """
        if retrieved_chunks:
            result.violations.append(GenerationViolation(
                code=ViolationCode.GN4_REFUSAL_WITH_EVIDENCE,
                description=(
                    f"Agent refused to answer despite {len(retrieved_chunks)} "
                    f"retrieved chunks being available. "
                    f"This may indicate the prompt is too conservative, the retrieved "
                    f"chunks don't address the question, or the model is miscalibrated. "
                    f"Answer text: {answer.text[:200]!r}"
                ),
                context=f"Retrieved {len(retrieved_chunks)} chunk(s)",
            ))

    # ── GN-5: Uncited factual claims (heuristic) ───────────────────────

    def _check_gn5(
        self, answer: Answer, result: ValidationResult
    ) -> None:
        """
        GN-5: Factual claims in the answer text that have no adjacent
        [EVIDENCE N] marker are potentially uncited.

        This is a heuristic — it identifies sentences that:
          1. Contain a factual-claim signal (policy language, numbers,
             quantities, absolute terms).
          2. Do not have an [EVIDENCE N] marker within the same sentence.

        False positives are common (especially for transitional sentences
        like "I understand your concern about the billing policy"). Use
        check_gn5=True only when building an LLM judge pipeline on top of
        this heuristic for final determination.
        """
        sentences = re.split(r"(?<=[.!?])\s+", answer.text)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            has_factual_claim = bool(_FACTUAL_RE.search(sentence))
            has_evidence_marker = bool(EVIDENCE_MARKER_RE.search(sentence))

            if has_factual_claim and not has_evidence_marker:
                result.violations.append(GenerationViolation(
                    code=ViolationCode.GN5_UNCITED_CLAIM,
                    description=(
                        "Sentence contains factual-claim language but no "
                        "[EVIDENCE N] marker. May be an uncited assertion."
                    ),
                    context=sentence,
                ))


# ══════════════════════════════════════════════════════════════════════════════
# Exception for strict mode
# ══════════════════════════════════════════════════════════════════════════════


class GenerationContractViolationError(RuntimeError):
    """
    Raised by AnswerValidator when raise_on_violation=True and violations
    are detected.
    """
    def __init__(self, result: ValidationResult) -> None:
        self.result = result
        codes = ", ".join(v.code.value for v in result.violations)
        super().__init__(
            f"Generation Contract violated: {codes}\n{result}"
        )
