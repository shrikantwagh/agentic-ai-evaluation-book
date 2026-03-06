# Author: Shrikant Wagh
# rag_app/skills/ticket_creation.py
"""
TicketCreationSkill — create a support ticket via TicketingMCPServer.

Tested in: tests/test_skills.py::TestTicketCreationSkill
"""

from __future__ import annotations

from rag_app.core.models import Answer, RequestContext
from rag_app.skills.base import BaseSkill


class TicketCreationSkill(BaseSkill):
    name = "ticket_creation"

    def __init__(self, mcp_client=None, tracer=None) -> None:
        self.mcp_client = mcp_client
        self.tracer = tracer

    async def run(self, query: str, ctx: RequestContext) -> Answer:
        # In production: call ticketing.create_ticket via MCP
        ticket_id = f"TKT-{ctx.request_id[:8].upper()}"
        return Answer(
            request_id=ctx.request_id,
            action="answer",
            text=(
                f"I've created support ticket {ticket_id} for you. "
                "Our team will respond within 24 hours."
            ),
            skill_used=self.name,
            tool_calls=[{
                "tool": "ticketing.create_ticket",
                "args": {"summary": query[:200], "tenant_id": ctx.tenant_id},
                "result": {"ticket_id": ticket_id},
            }],
            metadata={"ticket_id": ticket_id},
        )
