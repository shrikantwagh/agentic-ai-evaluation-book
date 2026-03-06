# Author: Shrikant Wagh
# rag_app/generation/generator.py
"""
GroundedGenerator — builds the grounded answer from retrieved chunks.

Responsibilities:
  1. Build a retrieval-augmented prompt from chunks + query
  2. Call the LLM (via the LLMClient interface)
  3. Parse [EVIDENCE N] markers in the LLM response into Citations
  4. Return an Answer with citations attached

The generator does NOT enforce ACL — that happened at retrieval.
The generator does NOT validate citations — that's the AnswerValidator.
It is the generation layer only.
"""

from __future__ import annotations

import re

from rag_app.core.models import Answer, Citation, Chunk, RequestContext
from rag_app.generation.llm import LLMClient


PROMPT_TEMPLATE = """\
You are a helpful customer support assistant. Answer the user's question
using ONLY the evidence passages provided. If the evidence does not contain
the answer, say so — do not use your general knowledge.

When you cite a passage, use [EVIDENCE N] where N is the passage number.
Every factual claim must have a citation.

Evidence passages:
{evidence}

User question: {query}

Answer:"""


class GroundedGenerator:
    """
    Generates a grounded Answer from retrieved Chunks.

    In tests, the LLM is replaced by FakeLLM which returns a fixed string.
    The citation parsing logic is the same regardless of LLM — it's tested
    independently in tests/test_generation.py.
    """

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def generate(
        self,
        query: str,
        chunks: list[Chunk],
        ctx: RequestContext,
    ) -> Answer:
        if not chunks:
            return Answer(
                request_id=ctx.request_id,
                action="refuse",
                text="I don't have enough information to answer that question.",
                skill_used="grounded_answering",
            )

        evidence = "\n\n".join(
            f"[EVIDENCE {i + 1}]\n{c.text}" for i, c in enumerate(chunks)
        )
        prompt = PROMPT_TEMPLATE.format(evidence=evidence, query=query)
        response_text = await self.llm.complete(prompt)

        citations = self._parse_citations(response_text, chunks)

        return Answer(
            request_id=ctx.request_id,
            action="answer",
            text=response_text,
            citations=citations,
            skill_used="grounded_answering",
        )

    def _parse_citations(self, text: str, chunks: list[Chunk]) -> list[Citation]:
        """
        Parse [EVIDENCE N] markers in the LLM response into Citation objects.
        Only markers that reference a valid chunk index are included.
        """
        citations: list[Citation] = []
        seen: set[int] = set()

        for match in re.finditer(r"\[EVIDENCE (\d+)\]", text):
            idx = int(match.group(1)) - 1  # 1-based → 0-based
            if 0 <= idx < len(chunks) and idx not in seen:
                seen.add(idx)
                chunk = chunks[idx]
                citations.append(
                    Citation.from_chunk(
                        chunk=chunk,
                        excerpt=chunk.text[:200],
                        score=chunk.score,
                    )
                )
        return citations
