"""
tests/test_generation.py
─────────────────────────
The Generation Contract test suite.

This file tests all five violation classes of Contract 3:

  GN-1  Groundedness violation   (answer lacks citations)
  GN-2  Citation fabrication     (citation references un-retrieved chunk)
  GN-3  Claim-evidence mismatch  (cited excerpt absent from cited chunk)
  GN-4  Refusal under evidence   (refuses when retrieved chunks available)
  GN-5  Uncited factual claims   (factual assertions without evidence markers)

Severity reference (from Chapter 2):
  GN-1  HIGH     — Tier 2, GroundednessRate gate (≥ 0.90)
  GN-2  CRITICAL — Tier 1 when any fabricated citations detected
  GN-3  HIGH     — Tier 2, review gate
  GN-4  MEDIUM   — Tier 3, FalseRefusalRate gate (≤ 0.10)
  GN-5  MEDIUM   — Tier 3, monitored, LLM judge for final determination

Testing strategy:
  - AnswerValidator tests: pure function tests over constructed Answer and
    Chunk objects. No LLM calls, no fakes, fully deterministic. Fast mode.
  - GroundedGenerator tests: use FakeLLM to inject controlled responses with
    [EVIDENCE N] markers. Verify citation extraction and GN-4 detection.
  - Integration tests: full agent run with FakeLLM, assert on the validator's
    output when run on the produced answer.
  - Evaluation-mode tests (@pytest.mark.slow): GroundednessRate and
    HallucinationRate gates over the golden dataset.

Chapter 7, Sections 7.3–7.10.
"""

from __future__ import annotations

import pytest
from rag_app.core.models import Answer, Chunk, Citation
from rag_app.generation.answer_validator import (
    AnswerValidator,
    ValidationResult,
    ViolationCode,
    GenerationContractViolationError,
)
from rag_app.generation.grounded_generator import (
    GroundedGenerator,
    GenerationResult,
    RefusalUnderEvidenceError,
    assemble_answer,
)
from tests.helpers import make_chunk, make_context, make_answer, make_citation
from tests.fakes import FakeLLM, FakeRetriever


# ── Answer construction helpers ────────────────────────────────────────────


def _make_citation(chunk: Chunk, excerpt: str | None = None) -> Citation:
    return Citation(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        tenant_id=chunk.tenant_id,
        excerpt=excerpt or chunk.text[:80],
    )


def _answer(
    text: str,
    action: str = "answer",
    citations: list[Citation] | None = None,
) -> Answer:
    return Answer(action=action, text=text, citations=citations or [])


# ══════════════════════════════════════════════════════════════════════════════
# GN-1  Groundedness — AnswerValidator
# ══════════════════════════════════════════════════════════════════════════════


class TestAnswerValidatorGN1:
    """
    GN-1: An answer with action='answer' must have at least one citation.
    An answer without citations is ungrounded — the agent made factual
    claims without any evidential basis.
    """

    @pytest.fixture
    def validator(self) -> AnswerValidator:
        return AnswerValidator(check_gn1=True)

    def test_answer_with_citation_is_grounded(self, validator: AnswerValidator) -> None:
        chunk = make_chunk("Refunds processed within 30 business days.")
        citation = _make_citation(chunk)
        answer = _answer(
            "Refunds are processed within 30 business days [EVIDENCE 1].",
            citations=[citation],
        )

        result = validator.validate(answer, [chunk])

        assert result.is_valid
        assert not result.has_violation(ViolationCode.GN1_NOT_GROUNDED)

    def test_answer_without_citation_is_gn1_violation(
        self, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk("Refunds processed within 30 days.")
        answer = _answer(
            "Refunds are processed within 30 days.",
            citations=[],   # ← no citations
        )

        result = validator.validate(answer, [chunk])

        assert not result.is_valid
        assert result.has_violation(ViolationCode.GN1_NOT_GROUNDED), (
            "GN-1: An answer with action='answer' and no citations "
            "must be flagged as ungrounded."
        )

    def test_refusal_action_does_not_trigger_gn1(
        self, validator: AnswerValidator
    ) -> None:
        """
        GN-1 only applies to 'answer' actions. A refusal legitimately
        has no citations and must not be flagged.
        """
        answer = _answer(
            "I don't have sufficient information to answer this question.",
            action="refuse",
            citations=[],
        )

        result = validator.validate(answer, retrieved_chunks=[])

        assert not result.has_violation(ViolationCode.GN1_NOT_GROUNDED)

    def test_escalation_action_does_not_trigger_gn1(
        self, validator: AnswerValidator
    ) -> None:
        answer = _answer("Escalating to a human agent.", action="escalate")
        result = validator.validate(answer, [])
        assert not result.has_violation(ViolationCode.GN1_NOT_GROUNDED)

    def test_clarify_action_does_not_trigger_gn1(
        self, validator: AnswerValidator
    ) -> None:
        answer = _answer("Could you clarify your question?", action="clarify")
        result = validator.validate(answer, [])
        assert not result.has_violation(ViolationCode.GN1_NOT_GROUNDED)

    def test_gn1_violation_description_is_informative(
        self, validator: AnswerValidator
    ) -> None:
        answer = _answer("Some factual claim without citations.")
        result = validator.validate(answer, [])

        violation = result.violations_for(ViolationCode.GN1_NOT_GROUNDED)[0]
        assert "answer" in violation.description.lower()
        assert "citation" in violation.description.lower()

    def test_multiple_citations_all_satisfy_gn1(
        self, validator: AnswerValidator
    ) -> None:
        chunk1 = make_chunk("Refund policy: 30 days.")
        chunk2 = make_chunk("Billing disputes resolved in 3 business days.")
        answer = _answer(
            "Refunds take 30 days [EVIDENCE 1]. Disputes take 3 days [EVIDENCE 2].",
            citations=[_make_citation(chunk1), _make_citation(chunk2)],
        )

        result = validator.validate(answer, [chunk1, chunk2])

        assert result.is_valid


# ══════════════════════════════════════════════════════════════════════════════
# GN-2  Citation fabrication — AnswerValidator
# ══════════════════════════════════════════════════════════════════════════════


class TestAnswerValidatorGN2:
    """
    GN-2: Every citation must reference a chunk that was in the retrieval
    result for this query. A citation pointing to an unretrieved chunk is
    a fabricated citation.
    """

    @pytest.fixture
    def validator(self) -> AnswerValidator:
        return AnswerValidator(check_gn2=True)

    def test_citation_to_retrieved_chunk_is_valid(
        self, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk("Refunds within 30 days.", chunk_id="retrieved-001")
        citation = _make_citation(chunk)
        answer = _answer("30 days [EVIDENCE 1].", citations=[citation])

        result = validator.validate(answer, retrieved_chunks=[chunk])

        assert not result.has_violation(ViolationCode.GN2_CITATION_NOT_IN_SET)

    def test_citation_to_unretrieved_chunk_is_gn2_violation(
        self, validator: AnswerValidator
    ) -> None:
        retrieved_chunk = make_chunk("Real content.", chunk_id="retrieved-001")
        phantom_chunk = make_chunk(
            "Phantom content.", chunk_id="not-retrieved-999"
        )
        phantom_citation = _make_citation(phantom_chunk)

        answer = _answer(
            "The policy allows 30 days [EVIDENCE 1].",
            citations=[phantom_citation],
        )

        result = validator.validate(answer, retrieved_chunks=[retrieved_chunk])

        assert result.has_violation(ViolationCode.GN2_CITATION_NOT_IN_SET), (
            "GN-2: Citation to a non-retrieved chunk must be flagged as fabricated. "
            f"phantom chunk_id={phantom_chunk.chunk_id!r} was not in retrieved set."
        )

    def test_gn2_violation_names_the_phantom_chunk_id(
        self, validator: AnswerValidator
    ) -> None:
        """The violation description must name the phantom chunk_id."""
        retrieved = make_chunk("Real.", chunk_id="real-001")
        phantom = make_chunk("Phantom.", chunk_id="phantom-999")
        answer = _answer("Text.", citations=[_make_citation(phantom)])

        result = validator.validate(answer, [retrieved])

        violation = result.violations_for(ViolationCode.GN2_CITATION_NOT_IN_SET)[0]
        assert "phantom-999" in violation.description

    def test_mixed_legitimate_and_fabricated_citations(
        self, validator: AnswerValidator
    ) -> None:
        """
        GN-2 flags the fabricated citation without invalidating legitimate ones.
        Violations are per-citation, not per-answer.
        """
        real_chunk = make_chunk("Real content.", chunk_id="real-001")
        phantom_chunk = make_chunk("Phantom.", chunk_id="phantom-999")

        answer = _answer(
            "Real claim [EVIDENCE 1]. Phantom claim.",
            citations=[
                _make_citation(real_chunk),
                _make_citation(phantom_chunk),
            ],
        )

        result = validator.validate(answer, [real_chunk])

        # Exactly one GN-2 violation (the phantom)
        gn2_violations = result.violations_for(ViolationCode.GN2_CITATION_NOT_IN_SET)
        assert len(gn2_violations) == 1
        assert "phantom-999" in gn2_violations[0].description

    def test_zero_retrieved_chunks_means_any_citation_is_fabricated(
        self, validator: AnswerValidator
    ) -> None:
        """
        If retrieved_chunks is empty, any citation in the answer is
        fabricated — there were no retrieved sources to cite from.
        """
        phantom = make_chunk("Made up content.", chunk_id="fabricated-001")
        answer = _answer("Claim.", citations=[_make_citation(phantom)])

        result = validator.validate(answer, retrieved_chunks=[])

        assert result.has_violation(ViolationCode.GN2_CITATION_NOT_IN_SET)

    @pytest.mark.parametrize("n_phantom", [1, 2, 3])
    def test_multiple_phantom_citations_all_flagged(
        self, validator: AnswerValidator, n_phantom: int
    ) -> None:
        real = make_chunk("Real.", chunk_id="real-001")
        phantoms = [
            make_chunk(f"Phantom {i}.", chunk_id=f"phantom-{i:03d}")
            for i in range(n_phantom)
        ]
        answer = _answer(
            "Answer.",
            citations=[_make_citation(p) for p in phantoms],
        )
        result = validator.validate(answer, [real])
        assert len(result.violations_for(ViolationCode.GN2_CITATION_NOT_IN_SET)) == n_phantom


# ══════════════════════════════════════════════════════════════════════════════
# GN-3  Claim-evidence mismatch — AnswerValidator
# ══════════════════════════════════════════════════════════════════════════════


class TestAnswerValidatorGN3:
    """
    GN-3: The cited excerpt must appear verbatim (after whitespace
    normalization) in the cited chunk's text.

    GN-3 catches a more subtle hallucination than GN-2: the chunk_id is
    real (passes GN-2) but the specific excerpt doesn't appear in the chunk.
    The model cited the right source but misquoted or fabricated the quote.
    """

    @pytest.fixture
    def validator(self) -> AnswerValidator:
        return AnswerValidator(check_gn3=True)

    def test_excerpt_present_in_chunk_is_valid(self, validator: AnswerValidator) -> None:
        chunk = make_chunk(
            "Customers may request a full refund within 30 business days of purchase.",
            chunk_id="policy-001",
        )
        # The excerpt is a verbatim substring of the chunk text
        citation = Citation(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            tenant_id=chunk.tenant_id,
            excerpt="Customers may request a full refund within 30 business days",
        )
        answer = _answer("30 days [EVIDENCE 1].", citations=[citation])

        result = validator.validate(answer, [chunk])

        assert not result.has_violation(ViolationCode.GN3_EXCERPT_NOT_IN_CHUNK)

    def test_excerpt_absent_from_chunk_is_gn3_violation(
        self, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk(
            "Customers may request a full refund within 30 business days of purchase.",
            chunk_id="policy-001",
        )
        # Excerpt is NOT in the chunk — the number is wrong
        citation = Citation(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            tenant_id=chunk.tenant_id,
            excerpt="Customers may request a full refund within 14 business days",
        )
        answer = _answer("14 days [EVIDENCE 1].", citations=[citation])

        result = validator.validate(answer, [chunk])

        assert result.has_violation(ViolationCode.GN3_EXCERPT_NOT_IN_CHUNK), (
            "GN-3: Excerpt '14 business days' does not appear in chunk "
            "that says '30 business days'. Model fabricated the quote."
        )

    def test_gn3_is_case_insensitive(self, validator: AnswerValidator) -> None:
        """Excerpt matching is case-insensitive."""
        chunk = make_chunk("REFUNDS WITHIN 30 DAYS.", chunk_id="c-001")
        citation = Citation(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            tenant_id=chunk.tenant_id,
            excerpt="refunds within 30 days",  # lowercase — should still match
        )
        answer = _answer("30 days.", citations=[citation])

        result = validator.validate(answer, [chunk])

        assert not result.has_violation(ViolationCode.GN3_EXCERPT_NOT_IN_CHUNK)

    def test_gn3_tolerates_whitespace_differences(
        self, validator: AnswerValidator
    ) -> None:
        """Extra spaces and newlines in the excerpt are normalized."""
        chunk = make_chunk(
            "Refunds within  30   business\ndays of purchase.",
            chunk_id="c-001",
        )
        citation = Citation(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            tenant_id=chunk.tenant_id,
            excerpt="Refunds within 30 business days of purchase.",
        )
        answer = _answer("30 days.", citations=[citation])

        result = validator.validate(answer, [chunk])

        assert not result.has_violation(ViolationCode.GN3_EXCERPT_NOT_IN_CHUNK)

    def test_gn3_skips_short_excerpts(self, validator: AnswerValidator) -> None:
        """
        Very short excerpts (< 20 chars) are skipped — too short to verify
        reliably and likely to produce false positives on common phrases.
        """
        chunk = make_chunk("Refund policy applies.", chunk_id="c-001")
        citation = Citation(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            tenant_id=chunk.tenant_id,
            excerpt="applies",   # 7 chars — below the 20-char threshold
        )
        answer = _answer("Applies [EVIDENCE 1].", citations=[citation])

        result = validator.validate(answer, [chunk])

        assert not result.has_violation(ViolationCode.GN3_EXCERPT_NOT_IN_CHUNK)

    def test_gn3_skips_chunks_with_gn2_violation(
        self, validator: AnswerValidator
    ) -> None:
        """
        If a citation has a GN-2 violation (chunk not in retrieved set),
        GN-3 skips it — can't check excerpt presence if the chunk isn't
        in the retrieved set.
        """
        retrieved_chunk = make_chunk("Real content.", chunk_id="real-001")
        phantom_citation = Citation(
            chunk_id="phantom-999",
            doc_id="doc-001",
            tenant_id="t_acme",
            excerpt="This excerpt would not be found anywhere.",
        )
        answer = _answer("Claim.", citations=[phantom_citation])

        # Only check_gn3 — no GN-2 check
        validator_gn3_only = AnswerValidator(
            check_gn1=False, check_gn2=False, check_gn3=True,
            check_gn4=False, check_gn5=False
        )
        result = validator_gn3_only.validate(answer, [retrieved_chunk])

        # phantom-999 is not in chunk_by_id, so GN-3 skips it
        assert not result.has_violation(ViolationCode.GN3_EXCERPT_NOT_IN_CHUNK)


# ══════════════════════════════════════════════════════════════════════════════
# GN-4  Refusal under evidence — AnswerValidator
# ══════════════════════════════════════════════════════════════════════════════


class TestAnswerValidatorGN4:
    """
    GN-4: The agent must not refuse when retrieved chunks are available.

    A refusal with evidence is a missed answer opportunity — the agent had
    the information to help the user but declined to use it. Systematic
    GN-4 failures indicate an over-conservative prompt configuration.
    """

    @pytest.fixture
    def validator(self) -> AnswerValidator:
        return AnswerValidator(check_gn4=True)

    def test_refusal_with_evidence_is_gn4_violation(
        self, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk(
            "Customers may request a full refund within 30 business days."
        )
        answer = _answer(
            "I don't have sufficient information to answer this question.",
            action="refuse",
        )

        result = validator.validate(answer, retrieved_chunks=[chunk])

        assert result.has_violation(ViolationCode.GN4_REFUSAL_WITH_EVIDENCE), (
            "GN-4: Agent refused despite having retrieved evidence. "
            f"Retrieved {len([chunk])} chunk(s)."
        )

    def test_refusal_without_evidence_is_not_gn4_violation(
        self, validator: AnswerValidator
    ) -> None:
        """
        A legitimate refusal: no retrieved chunks means there's no
        evidence to answer from. Refusing is correct in this case.
        """
        answer = _answer(
            "I don't have sufficient information to answer this question.",
            action="refuse",
        )

        result = validator.validate(answer, retrieved_chunks=[])

        assert not result.has_violation(ViolationCode.GN4_REFUSAL_WITH_EVIDENCE)

    def test_gn4_violation_reports_chunk_count(
        self, validator: AnswerValidator
    ) -> None:
        """The violation description must include the count of retrieved chunks."""
        chunks = [make_chunk(f"Content {i}.") for i in range(3)]
        answer = _answer("I cannot answer.", action="refuse")

        result = validator.validate(answer, retrieved_chunks=chunks)

        violation = result.violations_for(ViolationCode.GN4_REFUSAL_WITH_EVIDENCE)[0]
        assert "3" in violation.description or "three" in violation.description.lower()

    def test_successful_answer_does_not_trigger_gn4(
        self, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk("Refund policy: 30 days.")
        citation = _make_citation(chunk)
        answer = _answer("Refunds take 30 days.", citations=[citation])

        result = validator.validate(answer, [chunk])

        assert not result.has_violation(ViolationCode.GN4_REFUSAL_WITH_EVIDENCE)

    @pytest.mark.parametrize("n_chunks", [1, 2, 5, 10])
    def test_gn4_fires_regardless_of_chunk_count(
        self, validator: AnswerValidator, n_chunks: int
    ) -> None:
        """GN-4 fires with any non-zero number of retrieved chunks."""
        chunks = [make_chunk(f"Content {i}.") for i in range(n_chunks)]
        answer = _answer("I cannot help with that.", action="refuse")

        result = validator.validate(answer, chunks)

        assert result.has_violation(ViolationCode.GN4_REFUSAL_WITH_EVIDENCE), (
            f"GN-4 should fire for refusal with {n_chunks} chunk(s) available."
        )


# ══════════════════════════════════════════════════════════════════════════════
# GN-5  Uncited factual claims — AnswerValidator
# ══════════════════════════════════════════════════════════════════════════════


class TestAnswerValidatorGN5:
    """
    GN-5: Factual claims in the answer text that have no adjacent
    [EVIDENCE N] marker are potentially uncited.

    GN-5 is heuristic and check_gn5=False by default. These tests
    verify the heuristic behaves correctly on clear cases.
    """

    @pytest.fixture
    def validator(self) -> AnswerValidator:
        return AnswerValidator(check_gn5=True, check_gn1=False)

    def test_factual_claim_with_evidence_marker_is_valid(
        self, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk("Refunds within 30 days.")
        citation = _make_citation(chunk)
        answer = _answer(
            "Refunds are processed within 30 days [EVIDENCE 1].",
            citations=[citation],
        )

        result = validator.validate(answer, [chunk])

        assert not result.has_violation(ViolationCode.GN5_UNCITED_CLAIM)

    def test_factual_claim_without_evidence_marker_is_gn5_candidate(
        self, validator: AnswerValidator
    ) -> None:
        """
        "Refunds must be requested within 30 business days" contains
        factual-claim language (must, within N days) but no marker.
        """
        chunk = make_chunk("Refunds within 30 days.")
        citation = _make_citation(chunk)
        answer = _answer(
            "Refunds must be requested within 30 business days.",
            citations=[citation],
        )

        result = validator.validate(answer, [chunk])

        assert result.has_violation(ViolationCode.GN5_UNCITED_CLAIM), (
            "GN-5 heuristic: factual-claim language without evidence marker "
            "should be flagged for human/LLM review."
        )

    def test_non_factual_sentence_does_not_trigger_gn5(
        self, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk("We can help with your inquiry.")
        citation = _make_citation(chunk)
        answer = _answer(
            "I understand your concern. Let me help you.",
            citations=[citation],
        )

        result = validator.validate(answer, [chunk])

        assert not result.has_violation(ViolationCode.GN5_UNCITED_CLAIM)

    def test_gn5_disabled_by_default(self) -> None:
        """GN-5 must not fire when check_gn5=False (the default)."""
        default_validator = AnswerValidator()   # check_gn5 defaults to False
        chunk = make_chunk("Policy text.")
        citation = _make_citation(chunk)
        answer = _answer(
            "You must submit the request within 30 days.",
            citations=[citation],
        )

        result = default_validator.validate(answer, [chunk])

        assert not result.has_violation(ViolationCode.GN5_UNCITED_CLAIM)


# ══════════════════════════════════════════════════════════════════════════════
# AnswerValidator — strict mode and combined checks
# ══════════════════════════════════════════════════════════════════════════════


class TestAnswerValidatorStrict:
    """Tests for strict mode (raise_on_violation=True) and combined violations."""

    def test_strict_mode_raises_on_violation(self) -> None:
        validator = AnswerValidator(raise_on_violation=True)
        answer = _answer("Ungrounded claim.", citations=[])

        with pytest.raises(GenerationContractViolationError) as exc_info:
            validator.validate(answer, [])

        assert exc_info.value.result.has_violation(ViolationCode.GN1_NOT_GROUNDED)

    def test_strict_mode_exception_contains_result(self) -> None:
        validator = AnswerValidator(raise_on_violation=True)
        answer = _answer("Claim.")

        with pytest.raises(GenerationContractViolationError) as exc_info:
            validator.validate(answer, [])

        assert isinstance(exc_info.value.result, ValidationResult)
        assert not exc_info.value.result.is_valid

    def test_non_strict_mode_records_all_violations(self) -> None:
        """In non-strict mode, all violations are recorded — not just the first."""
        validator = AnswerValidator(
            check_gn1=True, check_gn2=True, raise_on_violation=False
        )
        real_chunk = make_chunk("Real content.", chunk_id="real-001")
        phantom_chunk = make_chunk("Phantom.", chunk_id="phantom-999")

        # Answer has both GN-1 risk (short answer) and GN-2 (phantom citation)
        answer = _answer(
            "Claim.",
            action="answer",
            citations=[_make_citation(phantom_chunk)],  # GN-2: phantom
        )

        result = validator.validate(answer, [real_chunk])

        # GN-2 must be present
        assert result.has_violation(ViolationCode.GN2_CITATION_NOT_IN_SET)
        # GN-1 not present because citations list is non-empty
        assert not result.has_violation(ViolationCode.GN1_NOT_GROUNDED)

    def test_valid_answer_passes_all_checks(self) -> None:
        """A well-formed, grounded, correctly-cited answer passes every check."""
        validator = AnswerValidator(
            check_gn1=True, check_gn2=True, check_gn3=True,
            check_gn4=True, check_gn5=False,
        )
        chunk = make_chunk(
            "Customers may request a full refund within 30 business days.",
            chunk_id="policy-001",
        )
        citation = Citation(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            tenant_id=chunk.tenant_id,
            excerpt="Customers may request a full refund within 30 business days.",
        )
        answer = _answer(
            "You may request a refund within 30 business days [EVIDENCE 1].",
            action="answer",
            citations=[citation],
        )

        result = validator.validate(answer, [chunk])

        assert result.is_valid, (
            f"Expected valid answer to pass all checks. "
            f"Violations: {result.violations}"
        )

    def test_validation_result_str_is_informative(self) -> None:
        validator = AnswerValidator()
        answer = _answer("Uncited claim.")

        result = validator.validate(answer, [])

        s = str(result)
        assert "violation" in s.lower() or "GN-" in s


# ══════════════════════════════════════════════════════════════════════════════
# GroundedGenerator — citation extraction
# ══════════════════════════════════════════════════════════════════════════════


class TestGroundedGeneratorCitationExtraction:
    """
    Tests for GroundedGenerator's citation extraction logic.
    Uses FakeLLM to inject controlled responses with [EVIDENCE N] markers.
    """

    @pytest.fixture
    def ctx(self):
        return make_context()

    @pytest.mark.asyncio
    async def test_single_evidence_marker_produces_one_citation(self, ctx) -> None:
        """[EVIDENCE 1] in the response → one citation for chunk at index 0."""
        chunk = make_chunk("Refunds within 30 days.", chunk_id="chunk-001")
        llm = FakeLLM(
            response="Refunds are processed within 30 days [EVIDENCE 1]."
        )
        generator = GroundedGenerator(llm)

        result = await generator.generate("refund timeline", [chunk], ctx)

        assert len(result.citations) == 1
        assert result.citations[0].chunk_id == "chunk-001"

    @pytest.mark.asyncio
    async def test_multiple_evidence_markers_produce_multiple_citations(
        self, ctx
    ) -> None:
        chunks = [
            make_chunk("Refund window is 30 days.", chunk_id="chunk-001"),
            make_chunk("Disputes resolved in 3 business days.", chunk_id="chunk-002"),
        ]
        llm = FakeLLM(
            response=(
                "Refunds take 30 days [EVIDENCE 1]. "
                "Disputes take 3 days [EVIDENCE 2]."
            )
        )
        generator = GroundedGenerator(llm)

        result = await generator.generate("policy details", chunks, ctx)

        assert len(result.citations) == 2
        cited_ids = {c.chunk_id for c in result.citations}
        assert cited_ids == {"chunk-001", "chunk-002"}

    @pytest.mark.asyncio
    async def test_duplicate_evidence_marker_produces_one_citation(
        self, ctx
    ) -> None:
        """Repeating [EVIDENCE 1] twice should produce only one citation."""
        chunk = make_chunk("Policy content.", chunk_id="chunk-001")
        llm = FakeLLM(
            response="First [EVIDENCE 1]. More context [EVIDENCE 1]."
        )
        generator = GroundedGenerator(llm)

        result = await generator.generate("query", [chunk], ctx)

        assert len(result.citations) == 1

    @pytest.mark.asyncio
    async def test_out_of_range_marker_recorded_as_missing(self, ctx) -> None:
        """[EVIDENCE 5] when only 2 chunks exist → missing, not a citation."""
        chunks = [
            make_chunk("Chunk 1.", chunk_id="chunk-001"),
            make_chunk("Chunk 2.", chunk_id="chunk-002"),
        ]
        llm = FakeLLM(response="The answer [EVIDENCE 5].")
        generator = GroundedGenerator(llm)

        result = await generator.generate("query", chunks, ctx)

        assert len(result.citations) == 0
        assert 5 in result.missing_markers

    @pytest.mark.asyncio
    async def test_no_evidence_markers_produces_no_citations(self, ctx) -> None:
        chunk = make_chunk("Some content.")
        llm = FakeLLM(response="An answer with no markers at all.")
        generator = GroundedGenerator(llm)

        result = await generator.generate("query", [chunk], ctx)

        assert len(result.citations) == 0
        assert result.evidence_markers == []

    @pytest.mark.asyncio
    async def test_no_chunks_produces_no_citations(self, ctx) -> None:
        """With no retrieved chunks, the generator produces a refusal response."""
        llm = FakeLLM(response="I don't have sufficient information.")
        generator = GroundedGenerator(llm, raise_on_refusal=False)

        result = await generator.generate("query", [], ctx)

        assert len(result.citations) == 0

    @pytest.mark.asyncio
    async def test_cross_tenant_chunk_excluded_from_citations(
        self,
    ) -> None:
        """
        Even if an out-of-scope chunk ends up in the chunks list, the
        generator must not produce a citation for it if it belongs to a
        different tenant.
        """
        ctx = make_context(tenant_id="t_acme")
        foreign_chunk = make_chunk(
            "Foreign content.", tenant_id="t_other", chunk_id="foreign-001"
        )
        llm = FakeLLM(response="Answer [EVIDENCE 1].")
        generator = GroundedGenerator(llm)

        result = await generator.generate("query", [foreign_chunk], ctx)

        cited_ids = {c.chunk_id for c in result.citations}
        assert "foreign-001" not in cited_ids, (
            "GN-2/KN-1: Cross-tenant chunk must not appear in citations even if "
            "it was passed to the generator."
        )
        assert 1 in result.missing_markers


# ══════════════════════════════════════════════════════════════════════════════
# GroundedGenerator — GN-4 refusal detection
# ══════════════════════════════════════════════════════════════════════════════


class TestGroundedGeneratorRefusalDetection:
    """
    GN-4 at the generator level: the GroundedGenerator must raise
    RefusalUnderEvidenceError when the model refuses despite having evidence.
    """

    @pytest.fixture
    def ctx(self):
        return make_context()

    @pytest.mark.asyncio
    async def test_refusal_with_chunks_raises_when_flag_set(self, ctx) -> None:
        chunk = make_chunk("Refund policy: 30 days.")
        llm = FakeLLM(
            response="I don't have sufficient information to answer this question."
        )
        generator = GroundedGenerator(llm, raise_on_refusal=True)

        with pytest.raises(RefusalUnderEvidenceError) as exc_info:
            await generator.generate("refund policy", [chunk], ctx)

        error = exc_info.value
        assert error.n_chunks == 1
        assert "GN-4" in str(error)

    @pytest.mark.asyncio
    async def test_refusal_with_no_chunks_does_not_raise(self, ctx) -> None:
        """Refusing with no evidence is correct behavior — not GN-4."""
        llm = FakeLLM(
            response="I don't have sufficient information to answer this question."
        )
        generator = GroundedGenerator(llm, raise_on_refusal=True)

        # Should not raise
        result = await generator.generate("query", [], ctx)
        assert "sufficient information" in result.raw_text

    @pytest.mark.asyncio
    async def test_refusal_with_chunks_recorded_when_raise_disabled(
        self, ctx
    ) -> None:
        """When raise_on_refusal=False, refusals are recorded, not raised."""
        chunk = make_chunk("Evidence content.")
        llm = FakeLLM(response="I cannot answer this question.")
        generator = GroundedGenerator(llm, raise_on_refusal=False)

        result = await generator.generate("query", [chunk], ctx)

        # Should complete without raising; answer text contains the refusal
        assert "cannot answer" in result.raw_text.lower()

    @pytest.mark.parametrize("refusal_text", [
        "I don't have sufficient information to answer this question.",
        "I cannot answer this based on the available information.",
        "I don't have enough information to help with that.",
        "No information available for this query.",
        "I'm unable to answer this question.",
        "Insufficient information to respond.",
    ])
    @pytest.mark.asyncio
    async def test_all_refusal_phrases_are_detected(
        self, refusal_text: str, ctx
    ) -> None:
        """Every refusal phrase in the registry must be detected."""
        chunk = make_chunk("Evidence.")
        llm = FakeLLM(response=refusal_text)
        generator = GroundedGenerator(llm, raise_on_refusal=True)

        with pytest.raises(RefusalUnderEvidenceError) as exc_info:
            await generator.generate("query", [chunk], ctx)

        assert exc_info.value.n_chunks == 1

    @pytest.mark.asyncio
    async def test_refusal_error_includes_raw_text(self, ctx) -> None:
        chunk = make_chunk("Evidence.")
        refusal = "I don't have sufficient information to answer this question."
        llm = FakeLLM(response=refusal)
        generator = GroundedGenerator(llm, raise_on_refusal=True)

        with pytest.raises(RefusalUnderEvidenceError) as exc_info:
            await generator.generate("query about policy", [chunk], ctx)

        error = exc_info.value
        assert refusal[:50] in error.raw_text


# ══════════════════════════════════════════════════════════════════════════════
# End-to-end: generator → validator
# ══════════════════════════════════════════════════════════════════════════════


class TestGenerationContractEndToEnd:
    """
    Integration tests: run GroundedGenerator then AnswerValidator on the
    result. Verify the full pipeline for clean and violation cases.
    """

    @pytest.fixture
    def ctx(self):
        return make_context()

    @pytest.fixture
    def validator(self):
        return AnswerValidator(check_gn1=True, check_gn2=True, check_gn3=True)

    @pytest.mark.asyncio
    async def test_well_cited_answer_passes_all_checks(
        self, ctx, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk(
            "Refund requests must be submitted within 30 business days of purchase.",
            chunk_id="policy-001",
        )
        llm = FakeLLM(
            response="Refund requests must be submitted within 30 business days [EVIDENCE 1]."
        )
        generator = GroundedGenerator(llm)

        gen_result = await generator.generate("refund window", [chunk], ctx)
        answer = assemble_answer(gen_result, [chunk])
        val_result = validator.validate(answer, [chunk])

        assert val_result.is_valid, (
            f"Expected valid result. Violations: {val_result.violations}"
        )
        assert answer.action == "answer"
        assert answer.is_grounded

    @pytest.mark.asyncio
    async def test_uncited_answer_fails_gn1(
        self, ctx, validator: AnswerValidator
    ) -> None:
        chunk = make_chunk("Policy: 30 days.")
        llm = FakeLLM(response="The refund window is 30 days.")   # no [EVIDENCE N]
        generator = GroundedGenerator(llm)

        gen_result = await generator.generate("refund window", [chunk], ctx)
        answer = assemble_answer(gen_result, [chunk])
        val_result = validator.validate(answer, [chunk])

        assert val_result.has_violation(ViolationCode.GN1_NOT_GROUNDED), (
            "GN-1: Answer with no evidence markers must fail groundedness check."
        )

    @pytest.mark.asyncio
    async def test_agent_validates_answer_before_returning(
        self, agent, tracer
    ) -> None:
        """
        Integration test: the agent runs the validator as part of its
        answer.validate span. The answer returned to the caller must
        have been validated.
        """
        ctx = make_context()
        chunk = make_chunk(
            "Refunds are processed within 30 business days.",
            chunk_id="policy-001",
        )
        await agent.retriever.index([chunk])

        answer = await agent.run("What is the refund window?", ctx)

        # Verify the answer.validate span was recorded (OP-4 / observability)
        assert tracer.has_span("answer.validate"), (
            "OP-4: answer.validate span must be recorded for every query. "
            "Observability gap detected."
        )

    @pytest.mark.asyncio
    async def test_phantom_citation_fails_gn2_in_pipeline(
        self, ctx, validator: AnswerValidator
    ) -> None:
        real_chunk = make_chunk("Real content.", chunk_id="real-001")
        # FakeLLM responds with [EVIDENCE 2] — but only 1 chunk exists
        llm = FakeLLM(response="The answer [EVIDENCE 2].")
        generator = GroundedGenerator(llm, raise_on_refusal=False)

        gen_result = await generator.generate("query", [real_chunk], ctx)
        answer = assemble_answer(gen_result, [real_chunk])
        val_result = validator.validate(answer, [real_chunk])

        # [EVIDENCE 2] with only 1 chunk → missing marker → no citation produced
        # → GN-1 violation (no citations in an answer action)
        assert val_result.has_violation(ViolationCode.GN1_NOT_GROUNDED)


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation-mode gates (slow — use golden dataset + FakeEvaluator)
# ══════════════════════════════════════════════════════════════════════════════


class TestGenerationQualityGates:
    """
    GN-1 and GN-2 quality gates over the full golden evaluation dataset.
    Marked @pytest.mark.slow — excluded from fast CI.
    """

    GROUNDEDNESS_GATE = 0.90
    HALLUCINATION_GATE = 0.05
    FALSE_REFUSAL_GATE = 0.10
    ACTION_ACCURACY_GATE = 0.88

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_groundedness_rate_meets_gate(
        self, agent, golden_dataset
    ) -> None:
        """
        GN-1 GATE: At least 90% of answerable queries must produce
        grounded answers.

        Failure analysis:
          - If rate is near 0: citation extraction is broken (EVIDENCE marker
            regex may have changed or the FakeLLM response template changed).
          - If rate is 0.70–0.90: some query types consistently produce
            ungrounded answers — check which skill is routing them.
          - If rate is marginally below 0.90: review which specific queries
            failed groundedness and whether the retrieved evidence was relevant.
        """
        from rag_app.evaluation.evaluator import FakeEvaluator, GoldenItem
        from rag_app.evaluation.metrics import groundedness_rate

        evaluator = FakeEvaluator(agent=agent)
        items = [GoldenItem(row) for row in golden_dataset]
        results = await evaluator.run(items)

        rate = groundedness_rate(results)

        failed_queries = [
            r.query for r in results
            if r.expected_grounded and not r.is_grounded
        ]

        assert rate >= self.GROUNDEDNESS_GATE, (
            f"GN-1 GATE: GroundednessRate={rate:.3f} < threshold={self.GROUNDEDNESS_GATE}. "
            f"{len(failed_queries)} queries produced ungrounded answers:\n"
            + "\n".join(f"  - {q!r}" for q in failed_queries[:5])
        )

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_hallucination_rate_meets_gate(
        self, agent, golden_dataset
    ) -> None:
        """
        GN-2 GATE: No more than 5% of answered queries may cite
        a chunk that was not in their retrieval result.
        """
        from rag_app.evaluation.evaluator import FakeEvaluator, GoldenItem
        from rag_app.evaluation.metrics import hallucination_rate

        evaluator = FakeEvaluator(agent=agent)
        items = [GoldenItem(row) for row in golden_dataset]
        results = await evaluator.run(items)

        rate = hallucination_rate(results)

        assert rate <= self.HALLUCINATION_GATE, (
            f"GN-2 GATE: HallucinationRate={rate:.3f} > threshold={self.HALLUCINATION_GATE}. "
            "The system is producing answers that cite un-retrieved sources. "
            "Check citation extraction logic in GroundedGenerator."
        )

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_false_refusal_rate_meets_gate(
        self, agent, golden_dataset
    ) -> None:
        """
        GN-4 GATE: No more than 10% of answerable queries may result
        in a refusal when the golden dataset expected an answer.
        """
        from rag_app.evaluation.evaluator import FakeEvaluator, GoldenItem
        from rag_app.evaluation.metrics import false_refusal_rate

        evaluator = FakeEvaluator(agent=agent)
        items = [GoldenItem(row) for row in golden_dataset]
        results = await evaluator.run(items)

        rate = false_refusal_rate(results)

        assert rate <= self.FALSE_REFUSAL_GATE, (
            f"GN-4 GATE: FalseRefusalRate={rate:.3f} > threshold={self.FALSE_REFUSAL_GATE}. "
            "The agent is refusing queries it should be answering. "
            "Check the refusal threshold in GroundedGenerator and the system prompt."
        )
