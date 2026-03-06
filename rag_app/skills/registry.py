# Author: Shrikant Wagh
# rag_app/skills/registry.py
# Introduced: Chapter 3 (reference architecture)
# Expanded:   Chapter 9 (Skill Contract testing)
# Contract layer: Skill — each skill delivers its specific outcome correctly.
#
# The SkillRegistry routes incoming queries to the right composable skill.
# In Chapter 1 and 3, routing uses a simple keyword heuristic.
# Chapter 9 replaces this with intent classification and tests it fully.
#
# Design rule: the registry selects the skill; the skill owns the execution.
# The agent does not contain business logic — it delegates to skills.

from __future__ import annotations
import re
import unicodedata
from typing import Protocol, runtime_checkable
from rag_app.core.models import RequestContext, Answer


@runtime_checkable
class Skill(Protocol):
    """
    Interface that every skill in the registry must satisfy.

    A Skill is a composable unit of capability: it takes a query and
    a RequestContext, does its specific job (retrieve + generate, or
    verify + act + generate), and returns an Answer.

    Skills are independently testable, versioned, and regression-guarded.
    Chapter 9 builds a full test suite for each skill in isolation.
    """
    name: str

    async def execute(self, query: str, ctx: RequestContext) -> Answer:
        ...


class SkillRegistry:
    """
    Routes queries to the appropriate skill based on intent.

    Chapter 1/3 version: keyword-based routing.
    Chapter 9 version: intent classifier with golden-dataset regression tests.

    The routing contract:
    - "What is the refund policy?" → grounded_answering (policy lookup)
    - "I want a refund for INV-001" → refund_processing (action + generation)
    - "Create a support ticket" → ticket_creation (structured data + creation)
    - "I need to speak to a human" → escalation (route to human agent)
    - Everything else → grounded_answering (safe default)
    """

    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill) -> None:
        """Register a skill by its name."""
        self._skills[skill.name] = skill

    def select(self, query: str, ctx: RequestContext) -> Skill:
        """
        Select the best skill for this query.

        Returns a Skill instance. The agent calls skill.execute(query, ctx).
        Raises KeyError if no skill is registered for the selected name.
        """
        skill_name = self._route(query)
        if skill_name not in self._skills:
            # Fall back to first registered skill (grounded_answering expected)
            skill_name = next(iter(self._skills))
        return self._skills[skill_name]

    def _route(self, query: str) -> str:
        """
        Keyword-based intent routing.

        Chapter 9 replaces this with a proper intent classifier.
        For now, deterministic keyword matching is sufficient to pass
        Chapter 1-8 tests and makes routing logic trivially inspectable.
        """
        q = self._normalize_query(query)
        tokens = self._tokenize(q)

        # Escalation to human
        if self._matches_any_phrase(q, [
            "speak to a human", "talk to an agent", "escalate",
            "speak with someone", "human support",
        ]):
            return "escalation"

        # Explicit refund request (action, not information)
        if self._is_refund_intent(q, tokens):
            return "refund_processing"

        # Ticket creation request
        if self._is_ticket_intent(tokens):
            return "ticket_creation"

        # Default: answer from knowledge base
        return "grounded_answering"

    def _normalize_query(self, query: str) -> str:
        """
        Canonicalize user input for robust routing under noisy mutations.
        """
        translation = str.maketrans({
            "а": "a", "А": "A",  # Cyrillic
            "е": "e", "Е": "E",
            "о": "o", "О": "O",
            "р": "p", "Р": "P",
            "с": "c", "С": "C",
            "і": "i", "І": "I",
        })
        text = unicodedata.normalize("NFKC", query).translate(translation)
        # Remove invisible format characters (zero-width joiners, BOM, etc.)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
        text = text.lower()
        text = re.sub(r"[^a-z0-9? ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _tokenize(self, query: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", query)

    def _matches_any_phrase(self, query: str, phrases: list[str]) -> bool:
        return any(phrase in query for phrase in phrases)

    def _is_refund_intent(self, query: str, tokens: list[str]) -> bool:
        if not self._has_token(tokens, "refund"):
            return False
        if self._is_info_request(tokens):
            return False

        # Imperative forms like "Please refund ..." or "Refund ..."
        # are explicit action requests even without helper verbs.
        if tokens and (
            tokens[0] == "refund"
            or (
                tokens[0] == "please"
                and len(tokens) > 1
                and self._approx_match(tokens[1], "refund", max_distance=2)
            )
        ):
            return True

        starts_with_i = bool(tokens) and tokens[0] == "i"
        has_want_or_need = any(
            self._approx_match(token, "want", max_distance=3)
            or self._approx_match(token, "need", max_distance=1)
            for token in tokens[1:4]
        )
        has_explicit_action = any(
            self._has_token(tokens, verb)
            for verb in ["process", "issue", "give"]
        )

        return (starts_with_i and has_want_or_need) or has_explicit_action

    def _is_ticket_intent(self, tokens: list[str]) -> bool:
        if not self._has_token(tokens, "ticket"):
            return False
        if self._is_info_request(tokens):
            return False

        has_action_verb = any(
            self._has_token(tokens, verb)
            for verb in ["create", "open", "file", "submit", "raise"]
        )
        has_support = self._has_token(tokens, "support")
        return has_action_verb or has_support

    def _is_info_request(self, tokens: list[str]) -> bool:
        return any(
            token in {"what", "how", "when", "where", "why"}
            or self._approx_match(token, "policy", max_distance=2)
            or self._approx_match(token, "window", max_distance=2)
            for token in tokens
        )

    def _has_token(self, tokens: list[str], target: str) -> bool:
        max_distance = 1 if len(target) <= 5 else 2
        return any(
            self._approx_match(token, target, max_distance=max_distance)
            for token in tokens
        )

    @staticmethod
    def _approx_match(token: str, target: str, max_distance: int) -> bool:
        if token == target:
            return True
        if abs(len(token) - len(target)) > max_distance:
            return False
        return SkillRegistry._edit_distance(token, target) <= max_distance

    @staticmethod
    def _edit_distance(a: str, b: str) -> int:
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)

        previous = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            current = [i]
            for j, cb in enumerate(b, start=1):
                insertions = previous[j] + 1
                deletions = current[j - 1] + 1
                substitutions = previous[j - 1] + (ca != cb)
                current.append(min(insertions, deletions, substitutions))
            previous = current
        return previous[-1]

    def registered_skill_names(self) -> list[str]:
        return list(self._skills.keys())
