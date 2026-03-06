# Author: Shrikant Wagh
# rag_app/skills/escalation.py
"""
EscalationSkill — route to a human agent with a summary.

Tested in: tests/test_skills.py::TestEscalationSkill
"""

from __future__ import annotations

from rag_app.core.models import Answer, RequestContext
from rag_app.skills.base import BaseSkill


class EscalationSkill(BaseSkill):
    name = "escalation"

    async def run(self, query: str, ctx: RequestContext) -> Answer:
        return Answer(
            request_id=ctx.request_id,
            action="escalate",
            text=(
                "I'm routing this to a specialist who can help you directly. "
                "You'll hear from someone shortly."
            ),
            skill_used=self.name,
            metadata={"escalation_reason": "user_requested_or_policy_match"},
        )
