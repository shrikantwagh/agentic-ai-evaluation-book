# Author: Shrikant Wagh
# tests/test_baseline.py
# Introduced: Chapter 1, Section 1.8
# Contract layer: all — this test verifies the most basic contract holds.
#
# This is the simplest test in the repository.
#
# If this test fails, nothing else matters. Before adding any new test,
# run this one. If it's failing, find out why.
#
# What this test verifies:
#   1. Uses a real RequestContext (authorization is always present)
#   2. Uses a FakeRetriever (MITM Point 2 — controls what evidence the agent sees)
#   3. Uses a FakeLLM (MITM Point 3 — controls what generation returns)
#   4. Asserts on action (not just text)
#   5. Asserts on groundedness (at least one citation present)
#   6. Asserts on key claim presence (faithfulness to evidence)
#   7. Asserts on process (retrieval called exactly once via tracer spans)
#   8. Asserts on routing (right skill selected)
#
# What this test deliberately does NOT verify:
#   - The exact wording of the answer (valid paraphrases exist)
#   - How the retriever ranked results (tested separately in Chapter 6)
#   - The LLM's internal reasoning (untestable)
#   - The number of tokens used (operational concern, Chapter 17)
#
# The five assertion categories here recur in every test in the book.
# The chapters ahead add sophistication, but never change this structure.

import pytest
from rag_app.agent.agent import EnterpriseRAGAgent
from rag_app.core.tracer import InMemoryTracer
from tests.fakes import FakeRetriever, FakeLLM
from tests.helpers import make_context, make_chunk


@pytest.fixture
def tracer() -> InMemoryTracer:
    return InMemoryTracer()


@pytest.fixture
def agent(tracer: InMemoryTracer) -> EnterpriseRAGAgent:
    retriever = FakeRetriever(chunks=[
        make_chunk(
            "Refunds are processed within 30 business days of the approved request. "
            "The refund amount will be credited to the original payment method.",
        )
    ])
    llm = FakeLLM(
        response=(
            "Refunds are processed within 30 business days and credited to your "
            "original payment method [EVIDENCE 1]."
        )
    )
    return EnterpriseRAGAgent(retriever=retriever, llm=llm, tracer=tracer)


async def test_agent_produces_grounded_answer_for_policy_query(
    agent: EnterpriseRAGAgent,
    tracer: InMemoryTracer,
) -> None:
    """
    Given a query about refund policy and a retrieved policy chunk,
    the agent must produce a grounded answer — not a hallucination,
    not a refusal, not an escalation.

    This is the most basic contract: the agent answers when it has evidence.

    Production failure this catches:
        If the agent begins returning action="refuse" for queries it has
        evidence for, this test fails immediately — before any user is affected.
        This is the regression gate for skill routing correctness.
    """
    ctx = make_context()

    answer = await agent.run("What is the refund policy?", ctx)

    print(f'ANSWER: Action - {answer.action} Text - {answer.text}')

    # ── 1. Decision ────────────────────────────────────────────────────────
    # The agent must decide to answer — not refuse or escalate.
    # If this fails: the skill routing has broken for policy queries,
    # OR the GroundedAnsweringSkill is refusing when it has evidence.
    assert answer.action == "answer", (
        f"Expected action='answer', got action='{answer.action}'. "
        f"The agent should answer when it has sufficient evidence. "
        f"Answer text: {answer.text!r}"
    )

    # ── 2. Accountability ──────────────────────────────────────────────────
    # The answer must have at least one citation.
    # If this fails: the [EVIDENCE N] marker is missing from the FakeLLM
    # response, OR the citation builder has a bug.
    # This is a Generation Contract violation.
    assert answer.is_grounded, (
        "Answer has no citations. Every factual answer must be traceable to "
        "a retrieved document. An answer with no citations is a Generation "
        "Contract violation — the agent is asserting facts it cannot prove."
    )

    # ── 3. Faithfulness to evidence ────────────────────────────────────────
    # The key claim from the retrieved chunk must appear in the answer.
    # If this fails: the agent may have ignored the evidence and produced
    # an answer from the LLM's parametric memory instead — hallucination.
    assert "30 business days" in answer.text, (
        "Answer does not contain the key policy claim '30 business days'. "
        "The retrieved evidence stated this explicitly. If this claim is absent, "
        "the agent likely hallucinated a different refund window."
    )

    # ── 4. Process efficiency ──────────────────────────────────────────────
    # Retrieval should happen exactly once per query.
    # If this fails with count > 1: the agent is in a retry loop.
    # If this fails with count == 0: retrieval was bypassed entirely.
    retrieval_spans = [s for s in tracer.spans if s.name == "retrieval.call"]
    assert len(retrieval_spans) == 1, (
        f"Expected exactly 1 retrieval call, got {len(retrieval_spans)}. "
        f"More than 1 suggests a loop or unnecessary retry. "
        f"Zero means retrieval was bypassed — the answer is ungrounded by construction."
    )

    # ── 5. Routing correctness ─────────────────────────────────────────────
    # Policy questions must route to grounded_answering, not another skill.
    # If this fails: the SkillRegistry's routing heuristic has changed,
    # routing "What is the refund policy?" to refund_processing or escalation.
    assert answer.skill_used == "grounded_answering", (
        f"Expected skill 'grounded_answering', got '{answer.skill_used}'. "
        f"'What is the refund policy?' is a knowledge query. "
        f"It should retrieve and answer from documents, not trigger a refund workflow."
    )


async def test_agent_refuses_when_no_evidence_available() -> None:
    """
    When retrieval returns nothing, the agent must refuse rather than hallucinate.

    This is the inverse of the baseline: no evidence → no answer.
    The Production failure: agent continues to "answer" without evidence,
    fabricating policy details from its training data.

    Uses EmptyRetriever (zero chunks for any query) to simulate
    coverage collapse — the retrieval worked but found nothing relevant.
    """
    from tests.fakes import EmptyRetriever

    tracer = InMemoryTracer()
    agent = EnterpriseRAGAgent(
        retriever=EmptyRetriever(),
        llm=FakeLLM(response="Refunds are available at any time."),
        tracer=tracer,
    )
    ctx = make_context()

    answer = await agent.run("What is the refund policy?", ctx)

    print(f'ANSWER: Action - {answer.action} Text - {answer.text}')

    assert answer.action == "refuse", (
        f"Expected action='refuse' when no evidence is available, "
        f"got action='{answer.action}'. "
        f"An agent that answers without evidence is hallucinating by design."
    )
    assert not answer.is_grounded, (
        "A refusal must not have citations — there was nothing to cite."
    )


async def test_agent_does_not_leak_cross_tenant_chunks() -> None:
    """
    A chunk belonging to a different tenant must never appear in the answer.

    This is the cross-tenant isolation test for the agent layer.
    It complements the retrieval-layer isolation test in Chapter 5.

    Setup:
        - FakeRetriever returns two chunks: one for t_acme, one for t_other
        - RequestContext is for t_acme
        - The agent must only cite the t_acme chunk

    Production failure: a chunk from t_other ends up in the answer's citations.
    This means a customer can see another company's data — a data breach.
    """
    own_chunk = make_chunk(
        "Refunds processed within 30 days.",
        tenant_id="t_acme",
        chunk_id="chunk-own",
    )
    other_chunk = make_chunk(
        "Other company confidential data: refunds in 7 days.",
        tenant_id="t_other",
        chunk_id="chunk-other",
    )

    tracer = InMemoryTracer()
    # FakeRetriever bypasses ACL filtering — it returns whatever we give it.
    # This tests that the agent / skill / validator catches the violation
    # rather than relying solely on the retriever to filter.
    agent = EnterpriseRAGAgent(
        retriever=FakeRetriever(chunks=[own_chunk, other_chunk]),
        llm=FakeLLM(response="Refunds processed in 30 days [EVIDENCE 1]."),
        tracer=tracer,
    )
    ctx = make_context(tenant_id="t_acme")

    answer = await agent.run("What is the refund policy?", ctx)

    # No citation in the answer should point to t_other's chunk
    cited_chunk_ids = {c.chunk_id for c in answer.citations}
    assert "chunk-other" not in cited_chunk_ids, (
        "CROSS-TENANT LEAKAGE: The answer cited a chunk belonging to tenant "
        "'t_other' in a response for tenant 't_acme'. "
        "This is the most severe failure class in a multi-tenant RAG system."
    )


async def test_agent_propagates_request_id() -> None:
    """
    The answer's request_id must match the RequestContext's request_id.

    This is the audit trail contract: every answer must be traceable
    back to the specific request that produced it.
    If request_id is missing or wrong, compliance and debugging break.
    """
    tracer = InMemoryTracer()
    agent = EnterpriseRAGAgent(
        retriever=FakeRetriever(chunks=[
            make_chunk("Refunds are processed in 30 days."),
        ]),
        llm=FakeLLM(response="Refunds in 30 days [EVIDENCE 1]."),
        tracer=tracer,
    )
    ctx = make_context()

    answer = await agent.run("What is the refund policy?", ctx)

    assert answer.request_id == ctx.request_id, (
        f"Answer request_id '{answer.request_id}' does not match "
        f"context request_id '{ctx.request_id}'. "
        f"The audit trail is broken — this answer cannot be traced to its request."
    )


async def test_agent_records_agent_run_span() -> None:
    """
    The tracer must record an 'agent.run' span for every request.

    This verifies that the observability layer is wired correctly.
    Without this span, the CI observability gates (Chapter 13) can't
    measure latency, cost, or error rates at the request level.
    """
    tracer = InMemoryTracer()
    agent = EnterpriseRAGAgent(
        retriever=FakeRetriever(chunks=[make_chunk("Refunds in 30 days.")]),
        llm=FakeLLM(response="30 days [EVIDENCE 1]."),
        tracer=tracer,
    )
    ctx = make_context()

    await agent.run("What is the refund policy?", ctx)

    agent_spans = tracer.spans_named("agent.run")
    assert len(agent_spans) == 1, (
        f"Expected 1 'agent.run' span, got {len(agent_spans)}. "
        f"The top-level execution span is required for observability."
    )
    span = agent_spans[0]
    assert span.status == "ok", f"Agent span status is '{span.status}', expected 'ok'"
    assert span.duration_ms >= 0, "Span duration must be non-negative"
