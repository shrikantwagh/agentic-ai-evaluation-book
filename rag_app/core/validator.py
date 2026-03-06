# Author: Shrikant Wagh
# rag_app/core/validator.py
# Introduced: Chapter 1 (as MITM Point 6 in architecture diagram)
# Expanded:   Chapter 7 (full groundedness checking logic)
# Contract layer: Generation — every claim must trace to a citation.
#
# The AnswerValidator is MITM Point 6: it sits between generation
# and the user-visible response. It checks the answer's contracts
# before the response leaves the system.
#
# In Chapter 1, this is a stub with the right interface.
# Chapter 7 replaces the body with full claim-level groundedness checking.

from __future__ import annotations
from dataclasses import dataclass, field
from rag_app.core.models import Answer, Chunk


@dataclass
class ValidationResult:
    """Result of validating a single Answer."""
    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.passed


class AnswerValidator:
    """
    Validates that an Answer satisfies the Generation Contract.

    Chapter 1 version: checks the structural invariants that can be
    verified without a language model — presence of citations, action
    validity, text non-emptiness for non-refusals.

    Chapter 7 version: adds claim-level groundedness checking using
    an LLM judge to verify every factual claim traces to a retrieved chunk.
    """

    VALID_ACTIONS = {"answer", "refuse", "escalate", "clarify"}

    def validate(
        self,
        answer: Answer,
        retrieved_chunks: list[Chunk] | None = None,
    ) -> ValidationResult:
        """
        Validate an answer against its structural contracts.

        Args:
            answer: The Answer to validate.
            retrieved_chunks: The chunks that were retrieved for this query.
                If provided, citation integrity is also checked.

        Returns:
            ValidationResult with passed=True if all contracts hold.
        """
        violations: list[str] = []
        warnings: list[str] = []

        # Contract: action must be one of the four valid values
        if answer.action not in self.VALID_ACTIONS:
            violations.append(
                f"Invalid action '{answer.action}'. "
                f"Must be one of: {self.VALID_ACTIONS}"
            )

        # Contract: non-refusals must have text
        if answer.action == "answer" and not answer.text:
            violations.append(
                "Answer action='answer' but text is empty. "
                "The agent must produce a response when it decides to answer."
            )

        # Contract: answers must be grounded (have at least one citation)
        if answer.action == "answer" and not answer.is_grounded:
            violations.append(
                "Answer action='answer' but no citations present. "
                "Every factual answer must trace to retrieved evidence. "
                "This is a Generation Contract violation."
            )

        # Contract: citations must point to chunks that were actually retrieved
        if retrieved_chunks is not None and answer.citations:
            retrieved_chunk_ids = {c.chunk_id for c in retrieved_chunks}
            for citation in answer.citations:
                if citation.chunk_id not in retrieved_chunk_ids:
                    violations.append(
                        f"Citation {citation.citation_id} points to chunk "
                        f"'{citation.chunk_id}' which was NOT in the retrieved "
                        f"results. This is a fabricated citation."
                    )

        # Warning (not violation): refusals should explain why
        if answer.action == "refuse" and not answer.text:
            warnings.append(
                "Refusal has no explanation text. "
                "Users should be told why their request cannot be fulfilled."
            )

        return ValidationResult(
            passed=len(violations) == 0,
            violations=violations,
            warnings=warnings,
        )
