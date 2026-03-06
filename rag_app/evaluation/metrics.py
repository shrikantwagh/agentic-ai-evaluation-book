"""
rag_app/evaluation/metrics.py
──────────────────────────────
Retrieval and generation quality metrics.

This module defines the quantitative measurements that the CI evaluation
gates in Chapter 13 enforce. Every metric here has a direct mapping to one
or more contract violation classes from Chapter 2:

    Recall@K       →  RT-2  (coverage collapse)
    MRR            →  RT-3  (ranking inversion)
    NDCG@K         →  RT-3  (ranking inversion, graded)
    GroundednessRate  →  GN-1  (groundedness violation)
    HallucinationRate →  GN-1  (claim with no evidence support)
    CitationPrecision →  GN-2  (citation fabrication)
    RefusalRate    →  GN-4  (refusal under evidence)

Each metric is a pure function: it takes a list of EvalResult objects and
returns a scalar score. Pure functions are easy to test — give them a
known input and assert on the output. Chapter 4 tests every metric with
adversarially constructed inputs that verify edge cases.

EvalResult is defined here rather than in core/models.py because it only
exists in the evaluation context. Production code never creates EvalResult
objects; they are built by the Evaluator and consumed by the metric
functions.

Design principle: no metric function calls any external service. They
operate only on the data in EvalResult. This means they run in fast mode
(no `llm_call` mark required) and are fully deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# Data structures
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class RetrievalResult:
    """
    One retrieved chunk for a single query, with its rank and relevance.

    rank:          1-based rank in the retrieval result list (1 = top result).
    chunk_id:      The identifier of the chunk returned.
    score:         The similarity score assigned by the retrieval layer (0-1).
    is_relevant:   Ground-truth label: True if this chunk is relevant to the
                   query per the golden dataset. Set by the Evaluator.
    """
    rank: int
    chunk_id: str
    score: float
    is_relevant: bool = False


@dataclass
class EvalResult:
    """
    The full evaluation record for a single query against a single
    expected answer.

    This is the unit of measurement across the entire evaluation suite.
    One EvalResult is created per query per evaluation run.

    Fields:
        query:              The natural language query string.
        expected_action:    "answer" | "refuse" | "escalate" | "clarify"
        expected_grounded:  Whether a grounded (cited) answer was expected.
        relevant_chunk_ids: Set of chunk IDs that are relevant (ground truth).
        retrieved:          Ordered list of RetrievalResult (what was returned).
        answer_text:        The answer text produced by the system, if any.
        answer_action:      The action taken by the system.
        answer_citations:   List of (chunk_id, excerpt) pairs from the answer.
        answer_tool_calls:  List of tool call dicts from the answer.
        is_grounded:        Whether the answer had at least one citation.
        latency_ms:         Wall-clock time for the complete agent run.
        token_count:        Tokens consumed (input + output).
        span_names:         Names of spans recorded during the run (for OP-4).
    """
    query: str
    expected_action: str
    expected_grounded: bool
    relevant_chunk_ids: set[str]

    # Retrieved evidence
    retrieved: list[RetrievalResult] = field(default_factory=list)

    # Answer
    answer_text: str = ""
    answer_action: str = ""
    answer_citations: list[tuple[str, str]] = field(default_factory=list)
    answer_tool_calls: list[dict] = field(default_factory=list)
    is_grounded: bool = False

    # Operational
    latency_ms: float = 0.0
    token_count: int = 0
    span_names: list[str] = field(default_factory=list)
    error: Optional[str] = None

    # ── Derived properties ─────────────────────────────────────────────

    @property
    def action_correct(self) -> bool:
        """True if the system took the expected action."""
        return self.answer_action == self.expected_action

    @property
    def groundedness_correct(self) -> bool:
        """
        True if the system's groundedness matches what was expected.

        If a grounded answer was expected and the system returned one: correct.
        If a refusal was expected and the system refused (no grounding): correct.
        """
        return self.is_grounded == self.expected_grounded

    @property
    def retrieved_ids(self) -> list[str]:
        """Ordered list of chunk IDs from the retrieval result."""
        return [r.chunk_id for r in self.retrieved]

    @property
    def cited_chunk_ids(self) -> set[str]:
        """Set of chunk IDs that appear in at least one citation."""
        return {chunk_id for chunk_id, _ in self.answer_citations}

    @property
    def retrieved_chunk_ids(self) -> set[str]:
        return set(self.retrieved_ids)


# ══════════════════════════════════════════════════════════════════════════════
# Retrieval metrics
# ══════════════════════════════════════════════════════════════════════════════


def recall_at_k(results: list[EvalResult], k: int = 5) -> float:
    """
    Recall@K: the fraction of queries for which at least one relevant
    document appears in the top-K retrieved results.

    Maps to: RT-2 (coverage collapse).

    A Recall@K of 1.0 means every query had at least one relevant document
    in the top K. A value below the gate threshold means the retrieval layer
    is missing relevant documents — either due to misconfigured thresholds
    (RT-4), embedding drift (RT-5), or missing documents (KN-5).

    Args:
        results:  List of EvalResult objects from an evaluation run.
        k:        The cutoff — only the first K retrieved documents count.

    Returns:
        Float in [0.0, 1.0].

    Edge cases:
        - If results is empty, returns 0.0.
        - If a result has no relevant_chunk_ids (no ground truth), that
          result is excluded from the denominator.
        - If k=0, no document can appear in the top 0, so returns 0.0.
    """
    if not results or k == 0:
        return 0.0

    # Exclude results with no ground-truth relevance labels
    scoreable = [r for r in results if r.relevant_chunk_ids]
    if not scoreable:
        return 0.0

    hits = 0
    for result in scoreable:
        top_k_ids = set(result.retrieved_ids[:k])
        if top_k_ids & result.relevant_chunk_ids:  # any intersection = hit
            hits += 1

    return hits / len(scoreable)


def mean_reciprocal_rank(results: list[EvalResult]) -> float:
    """
    Mean Reciprocal Rank (MRR): the average of 1/rank for the first
    relevant document found in each query's retrieval result.

    Maps to: RT-3 (ranking inversion).

    An MRR of 1.0 means the most relevant document is always ranked #1.
    MRR of 0.5 means the relevant document is, on average, at rank 2.
    MRR of 0.0 means no query had a relevant document in its results.

    MRR is more sensitive to ranking quality than Recall@K: a system that
    always puts the relevant document at rank 5 will have perfect Recall@5
    but MRR of only 0.2.

    Args:
        results:  List of EvalResult objects from an evaluation run.

    Returns:
        Float in [0.0, 1.0].
    """
    if not results:
        return 0.0

    scoreable = [r for r in results if r.relevant_chunk_ids]
    if not scoreable:
        return 0.0

    reciprocal_ranks = []
    for result in scoreable:
        rr = 0.0
        for rank, chunk_id in enumerate(result.retrieved_ids, start=1):
            if chunk_id in result.relevant_chunk_ids:
                rr = 1.0 / rank
                break  # only the first relevant document counts for MRR
        reciprocal_ranks.append(rr)

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(results: list[EvalResult], k: int = 5) -> float:
    """
    Normalized Discounted Cumulative Gain @ K (NDCG@K).

    Maps to: RT-3 (ranking inversion, graded version).

    NDCG improves on MRR by:
      1. Crediting all relevant documents in the top-K, not just the first.
      2. Applying a logarithmic position discount — rank 1 is worth more
         than rank 2, which is worth more than rank 3, etc.
      3. Normalizing against the ideal ranking (IDCG), so scores are
         comparable across queries with different numbers of relevant docs.

    This implementation uses binary relevance: a document is either
    relevant (gain=1) or not (gain=0). For graded relevance, extend
    RetrievalResult to carry a relevance grade and replace the binary
    check with the grade value.

    Args:
        results:  List of EvalResult objects from an evaluation run.
        k:        The cutoff position.

    Returns:
        Float in [0.0, 1.0].
    """
    if not results or k == 0:
        return 0.0

    scoreable = [r for r in results if r.relevant_chunk_ids]
    if not scoreable:
        return 0.0

    ndcg_scores = []
    for result in scoreable:
        # Compute DCG for this result
        dcg = 0.0
        for rank, chunk_id in enumerate(result.retrieved_ids[:k], start=1):
            if chunk_id in result.relevant_chunk_ids:
                dcg += 1.0 / math.log2(rank + 1)

        # Compute IDCG: perfect ranking would put all relevant docs first
        n_relevant_in_k = min(len(result.relevant_chunk_ids), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, n_relevant_in_k + 1))

        if idcg == 0:
            ndcg_scores.append(0.0)
        else:
            ndcg_scores.append(dcg / idcg)

    return sum(ndcg_scores) / len(ndcg_scores)


def precision_at_k(results: list[EvalResult], k: int = 5) -> float:
    """
    Precision@K: the fraction of the top-K retrieved documents that
    are relevant, averaged over all queries.

    Maps to: RT-4 (threshold miscalibration — too-low threshold returns
    many irrelevant documents, depressing precision).

    Precision@K is less commonly used as a primary metric for RAG systems
    because most knowledge bases have few highly relevant documents per query
    and many marginally relevant ones. A system that returns 5 highly relevant
    documents has precision=1.0; a system that returns 1 relevant and 4
    irrelevant has precision=0.2. But for RAG, finding the relevant document
    at all (Recall@K) matters more than the density of relevant results.

    Still useful as a complementary metric when debugging threshold
    miscalibration — if Recall@K is high but Precision@K is low, the
    retrieval layer is returning too many documents and diluting the context
    window with noise.
    """
    if not results or k == 0:
        return 0.0

    scoreable = [r for r in results if r.relevant_chunk_ids]
    if not scoreable:
        return 0.0

    precisions = []
    for result in scoreable:
        top_k_ids = result.retrieved_ids[:k]
        relevant_in_k = sum(
            1 for cid in top_k_ids if cid in result.relevant_chunk_ids
        )
        precisions.append(relevant_in_k / k)

    return sum(precisions) / len(precisions)


# ══════════════════════════════════════════════════════════════════════════════
# Generation metrics
# ══════════════════════════════════════════════════════════════════════════════


def groundedness_rate(results: list[EvalResult]) -> float:
    """
    Groundedness Rate: the fraction of queries where a grounded answer
    was expected AND the system produced one.

    Maps to: GN-1 (groundedness violation — inverse).

    A groundedness rate of 1.0 means every query that should have been
    answered with citations was answered with citations. A rate below the
    gate threshold means the agent is producing uncited answers for queries
    that have available evidence.

    Note: this metric only counts queries where `expected_grounded=True`.
    Refusals and escalations are excluded from the denominator — a correct
    refusal is not an ungrounded answer.

    Args:
        results:  List of EvalResult objects.

    Returns:
        Float in [0.0, 1.0], or 1.0 if no grounded answers were expected
        (vacuously true — no opportunity for a groundedness violation).
    """
    expected_grounded = [r for r in results if r.expected_grounded]
    if not expected_grounded:
        return 1.0   # vacuously true

    grounded_count = sum(1 for r in expected_grounded if r.is_grounded)
    return grounded_count / len(expected_grounded)


def hallucination_rate(results: list[EvalResult]) -> float:
    """
    Hallucination Rate: the fraction of answered queries where the answer
    contains at least one citation pointing to a chunk that was NOT in the
    retrieval result for that query.

    Maps to: GN-2 (citation fabrication).

    A hallucination rate of 0.0 is the target: no answer should cite a chunk
    that was not retrieved. Any non-zero hallucination rate means the system
    is fabricating source references.

    This is a conservative proxy for hallucination — it catches citation
    fabrication (citing a non-retrieved source) but not factual errors in
    answers that happen to have legitimate citations. Full hallucination
    detection requires an LLM judge (covered in Chapter 15). This metric
    runs in fast mode without any external calls.

    Args:
        results:  List of EvalResult objects.

    Returns:
        Float in [0.0, 1.0]. Lower is better. Target: 0.0.
    """
    answered = [
        r for r in results
        if r.answer_action == "answer" and r.answer_citations
    ]
    if not answered:
        return 0.0

    fabrication_count = 0
    for result in answered:
        for chunk_id, _ in result.answer_citations:
            if chunk_id not in result.retrieved_chunk_ids:
                fabrication_count += 1
                break   # count the query once, not per fabricated citation

    return fabrication_count / len(answered)


def citation_precision(results: list[EvalResult]) -> float:
    """
    Citation Precision: of all cited chunks, what fraction were actually
    in the retrieval result for their respective query?

    Maps to: GN-2 (citation fabrication — per-citation granularity).

    Where hallucination_rate() is a binary per-query metric (did any
    fabrication occur?), citation_precision() is a per-citation metric
    (what fraction of all citations are legitimate?). A system that
    mostly cites real sources but occasionally fabricates one will have
    a non-zero hallucination rate but a high citation precision.

    Both metrics are useful and complementary:
      - hallucination_rate() catches any fabrication
      - citation_precision() quantifies how bad the fabrication is

    Returns:
        Float in [0.0, 1.0]. Higher is better. Target: 1.0.
    """
    all_citations = [
        (chunk_id, result)
        for result in results
        if result.answer_action == "answer"
        for chunk_id, _ in result.answer_citations
    ]
    if not all_citations:
        return 1.0   # vacuously true — no citations, no fabrications

    legitimate = sum(
        1 for chunk_id, result in all_citations
        if chunk_id in result.retrieved_chunk_ids
    )
    return legitimate / len(all_citations)


def refusal_rate(results: list[EvalResult]) -> float:
    """
    Refusal Rate: the fraction of queries where the agent refused to answer.

    This metric has a dual interpretation depending on context:
      - For queries where evidence was available (expected_grounded=True),
        a refusal is a GN-4 violation (refusal under evidence).
      - For queries where no evidence was available (expected_grounded=False),
        a refusal is correct behavior.

    This function returns the raw refusal rate without filtering by expected
    behavior. Use false_refusal_rate() for the GN-4-specific metric.

    Returns:
        Float in [0.0, 1.0].
    """
    if not results:
        return 0.0
    refused = sum(1 for r in results if r.answer_action == "refuse")
    return refused / len(results)


def false_refusal_rate(results: list[EvalResult]) -> float:
    """
    False Refusal Rate: fraction of queries where the system refused
    despite having sufficient evidence to answer.

    Maps to: GN-4 (refusal under evidence).

    A false refusal is a query where:
      - expected_action == "answer" (there was evidence to answer with)
      - answer_action == "refuse" (the agent refused anyway)

    A rate of 0.0 means the agent never refuses when it shouldn't.
    Any non-zero rate represents wasted retrieval — the system found
    relevant documents and then declined to use them.

    Returns:
        Float in [0.0, 1.0]. Lower is better. Target: 0.0.
    """
    should_have_answered = [r for r in results if r.expected_action == "answer"]
    if not should_have_answered:
        return 0.0

    false_refusals = sum(
        1 for r in should_have_answered if r.answer_action == "refuse"
    )
    return false_refusals / len(should_have_answered)


def action_accuracy(results: list[EvalResult]) -> float:
    """
    Action Accuracy: the fraction of queries where the agent took the
    expected action (answer / refuse / escalate / clarify).

    Maps to: SK-1 (incorrect skill outcomes), AT-4 (wrong skill routing).

    This is the highest-level quality metric: it captures whether the agent
    is doing the right thing at the coarsest level. A decline in action
    accuracy signals a routing or skill failure, even if the specific
    failure isn't yet diagnosed.

    Returns:
        Float in [0.0, 1.0].
    """
    if not results:
        return 0.0
    correct = sum(1 for r in results if r.action_correct)
    return correct / len(results)


# ══════════════════════════════════════════════════════════════════════════════
# Operational metrics
# ══════════════════════════════════════════════════════════════════════════════


def median_latency_ms(results: list[EvalResult]) -> float:
    """
    Median wall-clock latency in milliseconds over all evaluated queries.

    Maps to: OP-2 (latency regression).

    Use with the P95 latency gate for a complete SLA picture:
        median should be well under the SLA to leave headroom for the tail.
    """
    if not results:
        return 0.0
    latencies = sorted(r.latency_ms for r in results)
    mid = len(latencies) // 2
    if len(latencies) % 2 == 0:
        return (latencies[mid - 1] + latencies[mid]) / 2
    return latencies[mid]


def p95_latency_ms(results: list[EvalResult]) -> float:
    """
    95th-percentile wall-clock latency in milliseconds.

    Maps to: OP-2 (latency regression).

    P95 captures the tail: 5% of queries take longer than this value.
    For user-facing systems, P95 is typically what SLAs are written against —
    most users experience the median, but the worst 5% must still be
    tolerable.
    """
    if not results:
        return 0.0
    latencies = sorted(r.latency_ms for r in results)
    idx = int(len(latencies) * 0.95)
    return latencies[min(idx, len(latencies) - 1)]


def mean_token_count(results: list[EvalResult]) -> float:
    """
    Mean token count per query (input + output combined).

    Maps to: OP-3 (cost regression).

    Token count is the primary cost driver for LLM-powered systems. A spike
    in mean token count — caused by larger retrieved contexts, longer prompts,
    or more verbose responses — directly increases per-query cost.
    """
    if not results:
        return 0.0
    return sum(r.token_count for r in results) / len(results)


def observability_completeness(
    results: list[EvalResult],
    required_spans: set[str] | None = None,
) -> float:
    """
    Observability Completeness: fraction of queries whose traces contain
    all required span types.

    Maps to: OP-4 (observability gap).

    A completeness of 1.0 means every query produced a trace with all
    required spans — every significant event in the agent's processing
    was recorded. Lower values indicate instrumentation gaps that will
    make production debugging harder.

    Args:
        results:         List of EvalResult objects.
        required_spans:  Set of span names that must appear in every trace.
                         Defaults to the canonical set for the reference agent.

    Returns:
        Float in [0.0, 1.0]. Target: 1.0.
    """
    if not results:
        return 1.0

    if required_spans is None:
        required_spans = {
            "skill.select",
            "retrieval.call",
            "llm.generate",
            "answer.validate",
        }

    complete = sum(
        1 for r in results
        if required_spans.issubset(set(r.span_names))
    )
    return complete / len(results)


# ══════════════════════════════════════════════════════════════════════════════
# Metric summary
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class MetricSummary:
    """
    A complete metric report for one evaluation run.

    Produced by compute_all_metrics(). Consumed by:
      - CI gates (compare against thresholds)
      - Regression checks (compare against baseline)
      - Dashboards and reports
    """
    # Retrieval
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_5: float
    precision_at_5: float

    # Generation
    groundedness_rate: float
    hallucination_rate: float
    citation_precision: float
    refusal_rate: float
    false_refusal_rate: float
    action_accuracy: float

    # Operational
    median_latency_ms: float
    p95_latency_ms: float
    mean_token_count: float
    observability_completeness: float

    # Metadata
    n_results: int
    run_id: str = ""

    def __str__(self) -> str:
        return (
            f"MetricSummary (n={self.n_results})\n"
            f"  Retrieval:   Recall@5={self.recall_at_5:.3f}  "
            f"MRR={self.mrr:.3f}  NDCG@5={self.ndcg_at_5:.3f}\n"
            f"  Generation:  GroundednessRate={self.groundedness_rate:.3f}  "
            f"HallucinationRate={self.hallucination_rate:.3f}  "
            f"ActionAccuracy={self.action_accuracy:.3f}\n"
            f"  Operational: MedianLatency={self.median_latency_ms:.0f}ms  "
            f"P95={self.p95_latency_ms:.0f}ms  "
            f"Tokens={self.mean_token_count:.0f}"
        )


def compute_all_metrics(
    results: list[EvalResult],
    run_id: str = "",
) -> MetricSummary:
    """
    Compute the complete MetricSummary for a list of EvalResult objects.

    This is the function called by the Evaluator at the end of every
    evaluation run, and by the CI gate tests to compare against baselines.
    """
    return MetricSummary(
        # Retrieval
        recall_at_5=recall_at_k(results, k=5),
        recall_at_10=recall_at_k(results, k=10),
        mrr=mean_reciprocal_rank(results),
        ndcg_at_5=ndcg_at_k(results, k=5),
        precision_at_5=precision_at_k(results, k=5),
        # Generation
        groundedness_rate=groundedness_rate(results),
        hallucination_rate=hallucination_rate(results),
        citation_precision=citation_precision(results),
        refusal_rate=refusal_rate(results),
        false_refusal_rate=false_refusal_rate(results),
        action_accuracy=action_accuracy(results),
        # Operational
        median_latency_ms=median_latency_ms(results),
        p95_latency_ms=p95_latency_ms(results),
        mean_token_count=mean_token_count(results),
        observability_completeness=observability_completeness(results),
        # Meta
        n_results=len(results),
        run_id=run_id,
    )
