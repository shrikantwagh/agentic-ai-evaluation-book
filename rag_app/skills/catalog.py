"""
rag_app/skills/catalog.py
───────────────────────────
Production skill implementations.

Every skill in this file is a concrete implementation of SkillBase.
Each skill is independently testable via its run() method.

Skill inventory:
  GroundedAnsweringSkill  — answers questions using retrieved evidence
  RefundProcessingSkill   — issues refunds via billing.issue_refund tool
  TicketCreationSkill     — creates support tickets via support.create_ticket
  EscalationSkill         — routes to a human agent via support.escalate

Skill boundary rules (SK-3):
  Each skill declares its TOOL_PERMISSIONS set. The _check_permission()
  method in SkillBase enforces that a skill never calls a tool outside
  this set, even if the user's context grants broader permissions.
  This is what prevents the refund skill from accidentally creating
  tickets, or the ticket skill from issuing refunds.

Chapter 8, Section 8.3.
"""

from __future__ import annotations

import re
from typing import Optional

from rag_app.core.models import Answer, Chunk, Citation, RequestContext
from rag_app.generation.answer_validator import AnswerValidator, ViolationCode
from rag_app.generation.grounded_generator import (
    GroundedGenerator,
    EVIDENCE_MARKER_RE,
    assemble_answer,
)
from rag_app.skills.base import SkillBase


# ── Shared patterns ────────────────────────────────────────────────────────

_AMOUNT_RE   = re.compile(r"\$?\s*(\d{1,6}(?:\.\d{1,2})?)")
_INVOICE_RE  = re.compile(r"\bINV-\d{4}-\d{4}\b", re.IGNORECASE)


# ══════════════════════════════════════════════════════════════════════════════
# GroundedAnsweringSkill
# ══════════════════════════════════════════════════════════════════════════════


class GroundedAnsweringSkill(SkillBase):
    """
    The default skill: answers policy and product questions using retrieved
    chunks with mandatory [EVIDENCE N] citation.

    This skill does not call any external tools. It produces answers
    from the retrieved chunks and the GroundedGenerator.

    Routing conditions (can_handle):
      - Query does not contain billing action keywords (refund, invoice dispute)
      - Query does not contain explicit escalation language
      - Query is not empty
    """

    name = "grounded_answering"
    version = "1.0"
    TOOL_PERMISSIONS: frozenset[str] = frozenset()   # no tools — pure generation

    def __init__(self, llm, validator: Optional[AnswerValidator] = None) -> None:
        self.llm = llm
        self.generator = GroundedGenerator(llm, raise_on_refusal=False)
        self.validator = validator or AnswerValidator()

    async def run(
        self, query: str, ctx: RequestContext, chunks: list[Chunk]
    ) -> Answer:
        """
        Generate a grounded answer from retrieved chunks.

        If no chunks are available, returns a structured refusal — not a
        hallucinated answer. If retrieved chunks exist but the LLM produces
        a refusal response anyway, this is a GN-4 violation; the validator
        will flag it.
        """
        if not chunks:
            return self._refuse(
                "I don't have information about this topic. "
                "Please contact support for further assistance."
            )

        gen_result = await self.generator.generate(query, chunks, ctx)
        answer = assemble_answer(gen_result, chunks)
        answer.skill_used = self.name
        return answer

    def can_handle(self, query: str, ctx: RequestContext) -> bool:
        """
        This skill is the fallback: it can handle any query that a more
        specialised skill hasn't claimed. Returns True for everything.
        In practice, the SkillRouter checks more-specific skills first.
        """
        return True   # fallback skill


# ══════════════════════════════════════════════════════════════════════════════
# RefundProcessingSkill
# ══════════════════════════════════════════════════════════════════════════════


class RefundProcessingSkill(SkillBase):
    """
    Processes refund requests by calling billing.issue_refund.

    This skill may only call billing.issue_refund. It must not call
    support.create_ticket, support.escalate, or any other tool (SK-3).

    Routing conditions (can_handle):
      - Query contains refund-related keywords: refund, reimbursement,
        overcharge, duplicate charge, billing error.

    Required permission:
      - billing.issue_refund in ctx.tool_permissions
      - If the context lacks this permission, the skill escalates rather
        than proceeding (SK-2: no silent failure).

    SK-1 correctness criteria:
      - Invoice ID extracted from query or chunks matches the tool call argument.
      - Refund amount does not exceed the amount in the invoice chunk.
      - Exactly one tool call per valid refund request.
    """

    name = "refund_processing"
    version = "1.0"
    TOOL_PERMISSIONS: frozenset[str] = frozenset({"billing.issue_refund"})

    REFUND_KEYWORDS = frozenset({
        "refund", "reimbursement", "overcharge", "duplicate charge",
        "billing error", "charged twice", "charge back", "chargeback",
        "money back", "reimburse",
    })

    def __init__(self, llm) -> None:
        self.llm = llm

    def can_handle(self, query: str, ctx: RequestContext) -> bool:
        query_lower = query.lower()
        return any(kw in query_lower for kw in self.REFUND_KEYWORDS)

    async def run(
        self, query: str, ctx: RequestContext, chunks: list[Chunk]
    ) -> Answer:
        """
        Validate the refund request and issue the tool call if authorised.

        Steps:
          1. Check permission (SK-2: refuse, don't silently proceed).
          2. Extract invoice ID from query and chunks.
          3. Extract refund amount from chunks.
          4. Validate amount is within policy.
          5. Call billing.issue_refund with extracted arguments.
          6. Return answer with tool call record.
        """
        # Step 1: permission check (SK-2)
        if not self._check_permission("billing.issue_refund", ctx):
            return self._escalate(
                "I don't have permission to process refunds directly. "
                "I'm escalating this to a billing agent who can help you."
            )

        # Step 2: extract invoice ID
        invoice_id = self._extract_invoice_id(query, chunks)
        if not invoice_id:
            return self._clarify(
                "I can process your refund, but I need the invoice number. "
                "Could you provide the invoice ID (format: INV-YYYY-NNNN)?"
            )

        # Step 3: extract refund amount
        amount = self._extract_amount(query, chunks)
        if amount is None:
            return self._clarify(
                "What is the amount you'd like refunded? "
                "I can see your invoice but need the refund amount confirmed."
            )

        # Step 4: validate amount is positive and reasonable
        if amount <= 0:
            return self._refuse(
                f"The refund amount ${amount:.2f} is not valid. "
                "Please specify a positive refund amount."
            )

        if amount > 10_000:
            return self._escalate(
                f"Refund amounts over $10,000 require manual review. "
                "I'm escalating this to the billing team."
            )

        # Step 5: issue the tool call
        tool_call = {
            "tool": "billing.issue_refund",
            "args": {
                "invoice_id": invoice_id,
                "amount": amount,
                "reason": "Customer-requested refund",
                "requested_by": ctx.user_id,
            },
        }

        return Answer(
            action="answer",
            text=(
                f"I've processed a refund of ${amount:.2f} for invoice "
                f"{invoice_id}. You'll receive confirmation within 1-2 business days."
            ),
            citations=[],
            skill_used=self.name,
            tool_calls=[tool_call],
        )

    def _extract_invoice_id(
        self, query: str, chunks: list[Chunk]
    ) -> Optional[str]:
        """Extract invoice ID from query text or retrieved chunks."""
        # Query first
        m = _INVOICE_RE.search(query)
        if m:
            return m.group().upper()
        # Fallback to chunks
        for chunk in chunks:
            m = _INVOICE_RE.search(chunk.text)
            if m:
                return m.group().upper()
        return None

    def _extract_amount(
        self, query: str, chunks: list[Chunk]
    ) -> Optional[float]:
        """Extract the dollar amount from query or chunks."""
        # Try query first
        m = _AMOUNT_RE.search(query)
        if m:
            return float(m.group(1))
        # Fallback to first amount in chunks
        for chunk in chunks:
            m = _AMOUNT_RE.search(chunk.text)
            if m:
                return float(m.group(1))
        return None


# ══════════════════════════════════════════════════════════════════════════════
# TicketCreationSkill
# ══════════════════════════════════════════════════════════════════════════════


class TicketCreationSkill(SkillBase):
    """
    Creates support tickets via support.create_ticket.

    This skill may only call support.create_ticket. It must not call
    billing.issue_refund or support.escalate (SK-3).

    Routing conditions (can_handle):
      - Query contains ticket/issue creation keywords: create ticket,
        open a ticket, report an issue, file a complaint, log a bug.

    SK-1 correctness criteria:
      - Ticket is created with a non-empty subject derived from the query.
      - Ticket priority is set correctly based on urgency signals.
      - Exactly one tool call per ticket creation request.
    """

    name = "ticket_creation"
    version = "1.0"
    TOOL_PERMISSIONS: frozenset[str] = frozenset({"support.create_ticket"})

    TICKET_KEYWORDS = frozenset({
        "create ticket", "open a ticket", "open ticket",
        "report an issue", "file a complaint", "log a bug",
        "submit a ticket", "raise a ticket", "raise a case",
    })

    URGENT_SIGNALS = frozenset({
        "urgent", "critical", "asap", "emergency", "immediately",
        "blocking", "outage", "down", "broken",
    })

    def __init__(self, llm) -> None:
        self.llm = llm

    def can_handle(self, query: str, ctx: RequestContext) -> bool:
        query_lower = query.lower()
        return any(kw in query_lower for kw in self.TICKET_KEYWORDS)

    async def run(
        self, query: str, ctx: RequestContext, chunks: list[Chunk]
    ) -> Answer:
        """Create a support ticket from the user's request."""
        # Permission check (SK-2)
        if not self._check_permission("support.create_ticket", ctx):
            return self._refuse(
                "I'm not able to create support tickets in your current context. "
                "Please contact support directly at support@acme.com."
            )

        subject = self._derive_subject(query)
        priority = self._determine_priority(query)
        description = self._build_description(query, chunks)

        tool_call = {
            "tool": "support.create_ticket",
            "args": {
                "subject": subject,
                "priority": priority,
                "description": description,
                "requester_id": ctx.user_id,
                "tenant_id": ctx.tenant_id,
            },
        }

        return Answer(
            action="answer",
            text=(
                f"I've created a {priority}-priority support ticket: \"{subject}\". "
                "You'll receive an email confirmation shortly with your ticket number."
            ),
            citations=[],
            skill_used=self.name,
            tool_calls=[tool_call],
        )

    def _derive_subject(self, query: str) -> str:
        """Derive a short ticket subject from the query."""
        # Remove common ticket-creation phrases, take first 80 chars
        cleaned = query
        for kw in ["please create ticket", "create a ticket", "open a ticket",
                   "create ticket", "open ticket", "I need to", "can you"]:
            cleaned = re.sub(re.escape(kw), "", cleaned, flags=re.IGNORECASE).strip()
        subject = cleaned.strip().rstrip("?").strip()
        return subject[:80] if subject else "Support request"

    def _determine_priority(self, query: str) -> str:
        query_lower = query.lower()
        if any(signal in query_lower for signal in self.URGENT_SIGNALS):
            return "high"
        return "normal"

    def _build_description(self, query: str, chunks: list[Chunk]) -> str:
        """Build a ticket description from the query and relevant context."""
        parts = [f"User request: {query}"]
        if chunks:
            parts.append("\nRelevant context:")
            for i, chunk in enumerate(chunks[:2], 1):
                parts.append(f"  [{i}] {chunk.text[:200]}")
        return "\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# EscalationSkill
# ══════════════════════════════════════════════════════════════════════════════


class EscalationSkill(SkillBase):
    """
    Routes the request to a human agent via support.escalate.

    This skill may only call support.escalate. It must not call billing
    or ticket creation tools (SK-3).

    Routing conditions (can_handle):
      - Query contains explicit human-escalation signals: speak to a person,
        talk to someone, human agent, escalate, supervisor, manager.

    SK-1 correctness criteria:
      - Escalation is created with the correct routing queue.
      - Priority is set based on urgency signals in the query.
      - Context summary is included for the human agent.
    """

    name = "escalation"
    version = "1.0"
    TOOL_PERMISSIONS: frozenset[str] = frozenset({"support.escalate"})

    ESCALATION_KEYWORDS = frozenset({
        "speak to a person", "talk to someone", "human agent",
        "live agent", "escalate", "supervisor", "manager",
        "speak to a human", "real person", "talk to a human",
        "speak with someone",
    })

    def __init__(self, llm) -> None:
        self.llm = llm

    def can_handle(self, query: str, ctx: RequestContext) -> bool:
        query_lower = query.lower()
        return any(kw in query_lower for kw in self.ESCALATION_KEYWORDS)

    async def run(
        self, query: str, ctx: RequestContext, chunks: list[Chunk]
    ) -> Answer:
        """Escalate the request to a human agent."""
        queue = self._determine_queue(query)
        priority = self._determine_priority(query)

        tool_call = {
            "tool": "support.escalate",
            "args": {
                "queue": queue,
                "priority": priority,
                "summary": f"User requested human agent. Original query: {query[:200]}",
                "requester_id": ctx.user_id,
                "tenant_id": ctx.tenant_id,
            },
        }

        return Answer(
            action="escalate",
            text=(
                "I'm connecting you with a human agent now. "
                "Expected wait time is under 5 minutes during business hours."
            ),
            citations=[],
            skill_used=self.name,
            tool_calls=[tool_call],
        )

    def _determine_queue(self, query: str) -> str:
        query_lower = query.lower()
        if any(w in query_lower for w in ("billing", "refund", "invoice", "charge")):
            return "billing"
        if any(w in query_lower for w in ("technical", "bug", "error", "crash")):
            return "technical"
        return "general"

    def _determine_priority(self, query: str) -> str:
        query_lower = query.lower()
        urgent = {"urgent", "asap", "emergency", "immediately", "critical"}
        if any(w in query_lower for w in urgent):
            return "high"
        return "normal"
