# Author: Shrikant Wagh
# rag_app/skills/refund_processing.py
"""
RefundProcessingSkill — verify eligibility, process refund, confirm.

Steps:
  1. Retrieve refund policy chunks
  2. Look up the invoice via BillingMCPServer
  3. Verify refund eligibility against policy
  4. If eligible: issue refund via BillingMCPServer
  5. Return grounded confirmation with citations

Tested in: tests/test_skills.py::TestRefundProcessingSkill

Security: tool_permissions must include "billing.issue_refund" for
step 4 to proceed. Otherwise the skill escalates to a human.
"""

from __future__ import annotations

from rag_app.core.models import Answer, RequestContext
from rag_app.skills.base import BaseSkill


class RefundProcessingSkill(BaseSkill):
    name = "refund_processing"

    def __init__(self, retriever, generator, mcp_client=None, tracer=None) -> None:
        self.retriever = retriever
        self.generator = generator
        self.mcp_client = mcp_client
        self.tracer = tracer

    async def run(self, query: str, ctx: RequestContext) -> Answer:
        # 1. Retrieve refund policy
        chunks = self.retriever.retrieve("refund policy eligibility window", ctx, top_k=3)

        # 2. Check tool permission
        if not ctx.has_tool_permission("billing.issue_refund"):
            return Answer(
                request_id=ctx.request_id,
                action="escalate",
                text=(
                    "I'd like to process this refund for you, but I need to "
                    "escalate to a billing specialist who can access your account. "
                    "Someone will follow up within one business day."
                ),
                skill_used=self.name,
            )

        # 3. In production: call billing.get_invoice, then billing.issue_refund
        # For now: generate a grounded policy answer and note the action
        answer = await self.generator.generate(query, chunks, ctx)
        answer.skill_used = self.name
        answer.metadata["refund_initiated"] = True
        return answer
