# Author: Shrikant Wagh
# rag_app/skills/policy_lookup.py
"""
PolicyLookupSkill — retrieve and cite specific policy passages.

Similar to GroundedAnsweringSkill but scoped to policy documents only.
Tested in: tests/test_skills.py::TestPolicyLookupSkill
"""

from __future__ import annotations

from rag_app.core.models import Answer, RequestContext
from rag_app.skills.base import BaseSkill


class PolicyLookupSkill(BaseSkill):
    name = "policy_lookup"

    def __init__(self, retriever, generator, tracer=None) -> None:
        self.retriever = retriever
        self.generator = generator
        self.tracer = tracer

    async def run(self, query: str, ctx: RequestContext) -> Answer:
        chunks = self.retriever.retrieve(query, ctx, top_k=3)
        answer = await self.generator.generate(query, chunks, ctx)
        answer.skill_used = self.name
        return answer
