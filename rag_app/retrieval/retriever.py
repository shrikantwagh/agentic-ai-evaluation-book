"""
rag_app/retrieval/retriever.py
───────────────────────────────
VectorRetriever: the production retrieval component.

This module defines the interface all retrievers must satisfy, the
VectorRetriever that wraps a real vector store, and the RerankerPipeline
that applies a cross-encoder reranker as a second-stage filter.

The retrieval layer is responsible for four guarantees under the
Retrieval Contract (Chapter 2):

  RT-1  Authorization bypass   — never return chunks the context cannot see
  RT-2  Coverage collapse      — always return relevant chunks that exist
  RT-3  Ranking inversion      — return relevant chunks in relevance order
  RT-4  Threshold miscal.      — similarity threshold tuned to balance P/R
  RT-5  Query-doc mismatch     — embedding models aligned at index/query time

RT-1 is enforced in retrieve() by calling chunk.is_accessible_to(ctx) on
every candidate before it enters the result set. This is non-negotiable —
a fast-path optimization that skips the ACL check is a KN-1/RT-1 violation.

RT-2 and RT-3 are measured by Recall@K and MRR over the golden evaluation
dataset (Chapter 4). The retriever itself does not enforce these — they are
properties of how well it is configured, not of how it is coded. The
evaluation gates enforce them.

RT-4 is the similarity_threshold parameter. Tests for threshold
miscalibration use the ThresholdCalibrator helper in this module.

RT-5 is a configuration concern — the EmbeddingConfig ensures index-time
and query-time embedding models are the same. Tests for embedding alignment
use the EmbeddingAlignmentChecker.

For unit tests, FakeRetriever (tests/fakes/__init__.py) satisfies the
RetrieverProtocol. The VectorRetriever is only used in slow integration tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

from rag_app.core.models import Chunk, RequestContext


# ══════════════════════════════════════════════════════════════════════════════
# Protocol: the interface all retrievers must satisfy
# ══════════════════════════════════════════════════════════════════════════════


@runtime_checkable
class RetrieverProtocol(Protocol):
    """
    The interface the agent and tests expect from any retriever.

    Both VectorRetriever and FakeRetriever satisfy this protocol.
    The agent is typed against RetrieverProtocol, not VectorRetriever,
    so the fake can be swapped in without a code change.
    """

    async def search(
        self,
        query: str,
        ctx: RequestContext,
        top_k: int = 5,
    ) -> list[Chunk]: ...

    async def index(self, chunks: list[Chunk]) -> None: ...


# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class EmbeddingConfig:
    """
    Records which embedding model is used at index and query time.

    Both must be the same model. If they diverge (e.g., the model is
    updated between an indexing run and a live query), embeddings are
    no longer comparable and retrieval quality degrades silently — this
    is RT-5 (query-document semantic mismatch).

    The EmbeddingAlignmentChecker in this module tests that these match.
    """
    model_id: str
    model_version: str
    vector_dimension: int
    normalize_embeddings: bool = True

    def is_aligned_with(self, other: "EmbeddingConfig") -> bool:
        """
        True if both configs use the same model and version.
        Different normalisation settings with the same model are still misaligned.
        """
        return (
            self.model_id == other.model_id
            and self.model_version == other.model_version
            and self.normalize_embeddings == other.normalize_embeddings
        )


@dataclass
class RetrieverConfig:
    """
    Runtime configuration for VectorRetriever.

    similarity_threshold: Minimum cosine similarity for a chunk to be
        returned. Chunks with score < threshold are dropped even if they
        are in the top-K by raw score. Calibrated by ThresholdCalibrator.
    top_k_candidates: Number of candidates to fetch from the vector store
        before ACL filtering. Must be >= top_k to ensure enough candidates
        remain after filtering.
    reranker_enabled: Whether to apply cross-encoder reranking on the
        top_k_candidates before returning top_k results. Improves RT-3.
    """
    similarity_threshold: float = 0.70
    top_k_candidates: int = 20
    reranker_enabled: bool = False
    embedding: Optional[EmbeddingConfig] = None


# ══════════════════════════════════════════════════════════════════════════════
# VectorRetriever (stub — real implementation connects to a vector store)
# ══════════════════════════════════════════════════════════════════════════════


class VectorRetriever:
    """
    Production retriever that wraps a vector store.

    This is a structural stub showing the interface and the ACL enforcement
    logic. The actual vector store integration (Pinecone, Weaviate, pgvector)
    is injected via the vector_store parameter.

    The ACL enforcement and threshold filtering logic here is what the
    integration tests (tests/test_retrieval.py, class TestVectorRetrieverRT1)
    test. The correctness of the vector store query itself is tested via
    the evaluation gates (Recall@K, MRR) in tests/test_evaluation_gates.py.
    """

    def __init__(
        self,
        vector_store: "VectorStoreProtocol",
        config: Optional[RetrieverConfig] = None,
    ) -> None:
        self.vector_store = vector_store
        self.config = config or RetrieverConfig()

    async def search(
        self,
        query: str,
        ctx: RequestContext,
        top_k: int = 5,
    ) -> list[Chunk]:
        """
        Search for chunks relevant to the query, applying ACL and
        threshold filtering.

        Steps:
          1. Embed the query (handled by vector_store.search).
          2. Fetch top_k_candidates from the vector store.
          3. Apply ACL filtering — drop unauthorized chunks (RT-1).
          4. Apply threshold filtering — drop low-similarity chunks (RT-4).
          5. Apply deprecation filtering — drop deprecated chunks (KN-2).
          6. If reranker_enabled, rerank the candidates.
          7. Return top_k results.
        """
        candidates: list[Chunk] = await self.vector_store.search(
            query=query,
            top_k=self.config.top_k_candidates,
            tenant_id=ctx.tenant_id,   # pre-filter at the DB level where possible
        )

        # Stage 3: ACL filtering (RT-1)
        authorized = [c for c in candidates if c.is_accessible_to(ctx)]

        # Stage 4: Threshold filtering (RT-4)
        above_threshold = [
            c for c in authorized
            if c.score >= self.config.similarity_threshold
        ]

        # Stage 5: Deprecation filtering (KN-2)
        current = [c for c in above_threshold if not c.is_deprecated]

        # Stage 6: Optional reranking (RT-3)
        if self.config.reranker_enabled:
            current = await self._rerank(query, current)

        return current[:top_k]

    async def index(self, chunks: list[Chunk]) -> None:
        """Write chunks to the vector store."""
        await self.vector_store.index(chunks)

    async def _rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]:
        """Apply cross-encoder reranking. Stub — real impl uses a reranker model."""
        return sorted(chunks, key=lambda c: c.score, reverse=True)


# ══════════════════════════════════════════════════════════════════════════════
# ThresholdCalibrator
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ThresholdCalibrationResult:
    """
    Output of ThresholdCalibrator.calibrate().

    optimal_threshold: The threshold that maximises the F1 score on the
        calibration dataset — balancing recall (finding relevant docs)
        against precision (not returning irrelevant ones).
    precision_at_optimal: Precision at the optimal threshold.
    recall_at_optimal: Recall at the optimal threshold.
    f1_at_optimal: F1 score at the optimal threshold.
    threshold_curve: List of (threshold, precision, recall, f1) tuples
        for the full sweep, useful for plotting the precision-recall curve.
    """
    optimal_threshold: float
    precision_at_optimal: float
    recall_at_optimal: float
    f1_at_optimal: float
    threshold_curve: list[tuple[float, float, float, float]] = field(
        default_factory=list
    )


class ThresholdCalibrator:
    """
    Calibrate the similarity_threshold parameter for a retriever.

    The threshold is the single most impactful configuration parameter
    for retrieval quality:
      - Too high: relevant documents are dropped (RT-2 coverage collapse,
        high false negative rate).
      - Too low: irrelevant documents are returned (RT-4 precision loss,
        context window polluted with noise that may mislead generation).

    Calibration finds the threshold that maximises F1 on a labelled dataset.

    Usage:
        calibrator = ThresholdCalibrator()
        result = calibrator.calibrate(
            scored_pairs=[(chunk, is_relevant), ...],
            threshold_range=(0.50, 0.95),
            steps=18,
        )
        print(f"Optimal threshold: {result.optimal_threshold:.2f}")
        print(f"F1 at optimal: {result.f1_at_optimal:.3f}")

    scored_pairs is a list of (Chunk, bool) tuples where bool indicates
    whether the chunk is relevant for the query used to retrieve it.
    Generate these from the golden dataset by running retrieval and
    checking against relevant_chunk_ids.
    """

    def calibrate(
        self,
        scored_pairs: list[tuple[Chunk, bool]],
        threshold_range: tuple[float, float] = (0.50, 0.95),
        steps: int = 18,
    ) -> ThresholdCalibrationResult:
        """
        Sweep threshold values and find the one that maximises F1.

        Args:
            scored_pairs:     List of (chunk, is_relevant) from a
                              retrieval run over the calibration set.
            threshold_range:  (min, max) range to sweep.
            steps:            Number of threshold values to try.

        Returns:
            ThresholdCalibrationResult with optimal threshold and curve.
        """
        if not scored_pairs:
            return ThresholdCalibrationResult(
                optimal_threshold=0.70,
                precision_at_optimal=0.0,
                recall_at_optimal=0.0,
                f1_at_optimal=0.0,
            )

        lo, hi = threshold_range
        step_size = (hi - lo) / max(steps - 1, 1)
        thresholds = [lo + i * step_size for i in range(steps)]

        n_relevant = sum(1 for _, is_rel in scored_pairs if is_rel)
        if n_relevant == 0:
            return ThresholdCalibrationResult(
                optimal_threshold=lo,
                precision_at_optimal=0.0,
                recall_at_optimal=0.0,
                f1_at_optimal=0.0,
            )

        curve = []
        best_f1 = -1.0
        best_threshold = lo
        best_precision = 0.0
        best_recall = 0.0

        for threshold in thresholds:
            # Chunks returned at this threshold
            returned = [(c, r) for c, r in scored_pairs if c.score >= threshold]
            if not returned:
                curve.append((threshold, 0.0, 0.0, 0.0))
                continue

            tp = sum(1 for _, is_rel in returned if is_rel)
            fp = sum(1 for _, is_rel in returned if not is_rel)
            fn = n_relevant - tp

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            curve.append((threshold, precision, recall, f1))

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
                best_precision = precision
                best_recall = recall

        return ThresholdCalibrationResult(
            optimal_threshold=round(best_threshold, 4),
            precision_at_optimal=round(best_precision, 4),
            recall_at_optimal=round(best_recall, 4),
            f1_at_optimal=round(best_f1, 4),
            threshold_curve=curve,
        )


# ══════════════════════════════════════════════════════════════════════════════
# EmbeddingAlignmentChecker (RT-5)
# ══════════════════════════════════════════════════════════════════════════════


class EmbeddingAlignmentChecker:
    """
    Detects RT-5 (query-document semantic mismatch) by comparing the
    embedding config used at index time with the one used at query time.

    Usage in tests:
        index_config = EmbeddingConfig("text-embedding-3-small", "1.0", 1536)
        query_config = EmbeddingConfig("text-embedding-3-small", "1.0", 1536)
        checker = EmbeddingAlignmentChecker(index_config, query_config)
        assert checker.is_aligned

    Usage in CI:
        Load the index config from the vector store metadata.
        Load the query config from the application config file.
        Assert alignment before allowing a deployment.
    """

    def __init__(
        self,
        index_config: EmbeddingConfig,
        query_config: EmbeddingConfig,
    ) -> None:
        self.index_config = index_config
        self.query_config = query_config

    @property
    def is_aligned(self) -> bool:
        return self.index_config.is_aligned_with(self.query_config)

    def alignment_report(self) -> str:
        if self.is_aligned:
            return "Embedding configs are aligned."
        diffs = []
        if self.index_config.model_id != self.query_config.model_id:
            diffs.append(
                f"model_id: index={self.index_config.model_id!r} "
                f"vs query={self.query_config.model_id!r}"
            )
        if self.index_config.model_version != self.query_config.model_version:
            diffs.append(
                f"model_version: index={self.index_config.model_version!r} "
                f"vs query={self.query_config.model_version!r}"
            )
        if self.index_config.normalize_embeddings != self.query_config.normalize_embeddings:
            diffs.append(
                f"normalize_embeddings: index={self.index_config.normalize_embeddings} "
                f"vs query={self.query_config.normalize_embeddings}"
            )
        return "RT-5 MISALIGNMENT DETECTED:\n" + "\n".join(f"  {d}" for d in diffs)
