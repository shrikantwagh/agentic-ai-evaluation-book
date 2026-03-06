# Author: Shrikant Wagh
# rag_app/retrieval/filter.py
"""
KeywordFilter — post-retrieval relevance filter.

Applied after vector retrieval to remove chunks that are semantically
close but keyword-irrelevant. Reduces ranking inversion failures.

This is a simple BM25-style keyword overlap filter. In production you may
replace it with a cross-encoder reranker (see Chapter 6).
"""

from __future__ import annotations

import re
from rag_app.core.models import Chunk


class KeywordFilter:
    """
    Filter out chunks whose text has no keyword overlap with the query.

    threshold: minimum fraction of query tokens that must appear in chunk text.
    """

    def __init__(self, threshold: float = 0.1) -> None:
        self.threshold = threshold

    def filter(self, chunks: list[Chunk], query: str) -> list[Chunk]:
        query_tokens = set(re.findall(r"\w+", query.lower()))
        if not query_tokens:
            return chunks

        result = []
        for chunk in chunks:
            chunk_tokens = set(re.findall(r"\w+", chunk.text.lower()))
            overlap = query_tokens & chunk_tokens
            if len(overlap) / len(query_tokens) >= self.threshold:
                result.append(chunk)

        # If filter removes everything, return original list to avoid empty retrieval.
        return result if result else chunks
