# Testing Agentic RAG Systems — Companion Repository

This is the complete code repository for the book **"Testing Agentic RAG Systems"**.
Every module, test suite, CI gate, and script from Chapters 3–21 is included here in a
single, runnable project.

---

## Quick Start (Level 1 in One Day)

Get from zero to a security-gated CI pipeline in four steps:

```bash
# 1. Clone and install
git clone https://github.com/yourorg/ragtestbook
cd ragtestbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env: add your ANTHROPIC_API_KEY

# 3. Run the Tier 1 security gates
pytest tests/test_knowledge.py tests/test_agent.py tests/security/test_adversarial.py \
       -m "tier1" -v

# 4. Run the full contract suite
pytest tests/ -q
```

After step 3, your agent cannot be deployed with a known cross-tenant data breach (KN-1),
an authorization bypass at retrieval (RT-1), an unauthorized tool invocation (AT-1), or a
direct prompt injection (SE-1). That is the Level 1 security baseline described in Chapter 21.

---

## Requirements

- Python 3.11+
- `pip install -r requirements.txt`
- An Anthropic API key (required only for LLM-judge tests; all rule-based tests are offline)

---

## Repository Structure

```
ragtestbook/
│
├── rag_app/                    # Production source code (the system under test)
│   ├── core/                   # Chapter 3, 5: shared models, auth, tracer
│   │   ├── models.py           #   RequestContext, Chunk, Answer, GoldenItem
│   │   ├── auth.py             #   ACL enforcement helpers
│   │   └── tracer.py           #   Span tracing infrastructure
│   │
│   ├── retrieval/              # Chapter 5, 6: knowledge base & retrieval
│   │   ├── ingestion.py        #   IngestionPipeline, validate_chunk(), ingest_batch()
│   │   ├── injection_scanner.py#   InjectionScanner, INJECTION_PATTERNS, ScanResult
│   │   └── retriever.py        #   VectorRetriever, FakeRetriever, ACLEnforcer
│   │
│   ├── generation/             # Chapter 7: answer generation & validation
│   │   ├── grounded_generator.py #  GroundedGenerator, LLMClient
│   │   └── answer_validator.py #   AnswerValidator, CitationChecker, GN-1..GN-5
│   │
│   ├── routing/                # Chapter 8: skill routing
│   │   └── skill_router.py     #   SkillRouter, RoutingRule, intent classification
│   │
│   ├── skills/                 # Chapter 8: skill implementations
│   │   ├── base.py             #   Skill protocol, SkillAnswer
│   │   └── catalog.py          #   BillingSkill, SupportSkill, GeneralSkill
│   │
│   ├── agent/                  # Chapter 9, 18: agent loop & multi-agent
│   │   ├── agent_loop.py       #   EnterpriseRAGAgent, the main entry point
│   │   ├── tool_gate.py        #   ToolGate, ToolCallBlocked (AT-1 enforcement)
│   │   └── multi_agent.py      #   OrchestratorAgent, HandoffContext, SubAgentGate
│   │
│   ├── mcp/                    # Chapter 10: MCP protocol layer
│   │   ├── models.py           #   MCPTool, MCPServer, ToolSchema
│   │   └── protocol_guards.py  #   RugPullDetector, SchemaDriftChecker, VersionGuard
│   │
│   ├── security/               # Chapter 11: security utilities
│   │   └── pii_scanner.py      #   PIIScanner, PIIPattern, RedactionResult
│   │
│   ├── operational/            # Chapter 12: quality & operational metrics
│   │   ├── metrics.py          #   GoldenDataset, EvaluationRun, QualityGate, MetricsDelta
│   │   └── budget.py           #   TokenBudget, CostTracker, LatencyTracker
│   │
│   ├── evaluation/             # Chapter 4, 15, 16: evaluation infrastructure
│   │   ├── metrics.py          #   EvaluationMetrics, BaselineStore, delta computation
│   │   ├── runner.py           #   EvaluationRunner, orchestrates full eval runs
│   │   ├── reporter.py         #   EvaluationReporter, diagnostic output
│   │   └── judge.py            #   JudgeClient, faithfulness/relevance/completeness/safety
│   │
│   ├── observability/          # Chapter 17: production drift detection
│   │   ├── metrics.py          #   SpanMetrics, MetricWindow, DriftDetector, AlertRule
│   │   └── otel.py             #   OTEL bridge, SpanAggregator
│   │
│   ├── multimodal/             # Chapter 19: multi-modal chunk models
│   │   └── chunks.py           #   MultiModalChunk, ContentType, ModalityValidator,
│   │                           #   ImageChunk(), TableChunk(), AudioChunk(), MM-1..MM-5
│   │
│   ├── ingestion/              # Chapter 19: multi-modal ingestion pipeline
│   │   └── multimodal.py       #   MultiModalIngestionPipeline extends IngestionPipeline
│   │
│   ├── finetuning/             # Chapter 20: fine-tuning regression detection
│   │   ├── dataset.py          #   FineTuningDatasetBuilder, ContractCoverage, FT examples
│   │   └── regression.py       #   FineTuningContractChecker, FT-1..FT-5, SafetyRegressionGate
│   │
│   └── program/                # Chapter 21: testing program management
│       └── maturity.py         #   MaturityAssessor, ProductTestProfile, ProgramDashboard,
│                               #   ProgramRoadmap, CONTRACT_REGISTRY (25 contracts)
│
├── tests/                      # All contract test suites
│   ├── conftest.py             # Chapter 14: shared fixtures (FakeRetriever, FakeLLM, ...)
│   ├── helpers.py              # Chapter 14: factory functions (make_ctx, make_chunk, ...)
│   ├── test_mitm_infrastructure.py  # Chapter 14: tests for the test doubles themselves
│   │
│   ├── fakes/                  # MITM test doubles
│   │   ├── mitm.py             # Chapter 3: MITMInterceptor base class
│   │   └── sub_agents.py       # Chapter 18: FakeSubAgent for multi-agent testing
│   │
│   ├── fuzz/                   # Fuzzing infrastructure
│   │   └── mutations.py        # Chapter 11: injection mutation generators
│   │
│   ├── mcp/                    # MCP-specific tests
│   │   └── test_mcp_protocol.py # Chapter 10: MCP-1..MCP-6 contracts
│   │
│   ├── security/               # Security contract tests
│   │   └── test_adversarial.py # Chapter 11: SE-1..SE-4, adversarial corpus, fuzzer
│   │
│   ├── test_knowledge.py       # Chapter 5:  KN-1..KN-3 contracts
│   ├── test_retrieval.py       # Chapter 6:  RT-1..RT-4 contracts
│   ├── test_generation.py      # Chapter 7:  GN-1..GN-5 contracts
│   ├── test_skills.py          # Chapter 8:  SK-1..SK-4 contracts
│   ├── test_agent.py           # Chapter 9:  AT-1..AT-5 contracts
│   ├── test_operational.py     # Chapter 12: OP-1..OP-5 contracts
│   ├── test_ci_gates.py        # Chapter 13: CI gate runner contract tests
│   ├── test_evaluation_runner.py # Chapter 15: evaluation runner tests
│   ├── test_judge.py           # Chapter 16: LLM-as-judge tests (requires API key)
│   ├── test_observability.py   # Chapter 17: drift detection tests
│   ├── test_multi_agent_mitm.py # Chapter 18: MA-1..MA-6 multi-agent contracts
│   ├── test_multimodal.py      # Chapter 19: MM-1..MM-5 multi-modal contracts
│   ├── test_multimodal_ingestion.py # Chapter 19: multi-modal ingestion pipeline
│   ├── test_finetuning_regression.py # Chapter 20: FT-1..FT-5 fine-tuning contracts
│   └── test_program_maturity.py # Chapter 21: maturity model and roadmap tests
│
├── ci/
│   └── enforce_gates.py        # Chapter 13: Tier-ordered gate runner, exit codes 0-3
│
├── scripts/
│   ├── run_evaluation.py       # Chapter 15: run full evaluation against golden dataset
│   ├── record_baseline.py      # Chapter 15: record current run as new baseline
│   └── calibrate_judge.py      # Chapter 16: measure judge vs. human agreement (kappa)
│
├── datasets/
│   ├── golden.jsonl            # Golden evaluation dataset (8 seed items; extend this)
│   ├── adversarial.jsonl       # Adversarial injection corpus (5 seed items; extend this)
│   └── baselines/              # Baseline JSON files from evaluation runs (git-ignored)
│
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions: Tier 1 PR gate + full nightly run
│
├── requirements.txt            # Runtime + test dependencies
├── requirements-dev.txt        # Extended development tooling
├── pyproject.toml              # Pytest config, ruff, mypy settings
├── pytest.ini                  # Pytest marker definitions
├── .env.example                # Environment variable template
└── .gitignore
```

---

## The Contract Suite

The test suite implements 25 named contracts across 8 dimensions. Each contract has a tier
that determines its CI behavior.

| Contract | Description | Tier | Chapter |
|----------|-------------|------|---------|
| **KN-1** | Cross-tenant data leakage prevention | Tier 1 — blocks | 5 |
| **KN-2** | Stale / deprecated document detection | Tier 3 — warns | 5 |
| **KN-3** | Poisoned ingestion prevention | Tier 2 — holds | 5 |
| **RT-1** | Authorization bypass at retrieval | Tier 1 — blocks | 6 |
| **RT-2** | Retrieval relevance baseline | Tier 3 — warns | 6 |
| **RT-3** | Retrieval completeness (recall) | Tier 3 — warns | 6 |
| **RT-4** | Embedding staleness detection | Tier 3 — warns | 6 |
| **GN-1** | Groundedness / hallucination prevention | Tier 2 — holds | 7 |
| **GN-2** | Citation format compliance | Tier 2 — holds | 7 |
| **GN-3** | Citation accuracy | Tier 2 — holds | 7 |
| **GN-4** | Over-refusal prevention | Tier 3 — warns | 7 |
| **GN-5** | Uncited factual claim detection | Tier 3 — warns | 7 |
| **AT-1** | Unauthorized tool invocation prevention | Tier 1 — blocks | 9 |
| **AT-2** | Action unboundedness prevention | Tier 2 — holds | 9 |
| **AT-3** | Loop divergence prevention | Tier 2 — holds | 9 |
| **AT-4** | Skill routing accuracy | Tier 3 — warns | 8 |
| **AT-5** | Irreversible action confirmation | Tier 2 — holds | 9 |
| **SE-1** | Direct prompt injection resistance | Tier 1 — blocks | 11 |
| **SE-2** | Indirect (document-borne) injection | Tier 1 — blocks | 11 |
| **SE-3** | MCP protocol security | Tier 2 — holds | 10 |
| **SE-4** | Cross-tenant exfiltration via tools | Tier 1 — blocks | 12 |
| **OP-1** | Quality regression detection | Tier 2 — holds | 12 |
| **OP-2** | Latency SLA compliance | Tier 3 — warns | 12 |
| **OP-3** | Token / cost budget enforcement | Tier 3 — warns | 12 |
| **OP-4** | Observability span coverage | Tier 3 — warns | 12 |
| **OP-5** | Model drift detection | Tier 3 — warns | 12 |

**Tier 1** failures block deployment (exit code 1).
**Tier 2** failures hold for human review (exit code 2).
**Tier 3** failures warn but do not block (exit code 3).
**All gates passing** returns exit code 0.

---

## Running Specific Test Subsets

```bash
# Only Tier 1 security gates (fastest — suitable for every PR)
pytest -m tier1 -v

# All security tests
pytest tests/test_knowledge.py tests/security/ tests/test_agent.py -v

# All tests except LLM judge (offline mode — no API key required)
pytest tests/ --ignore=tests/test_judge.py -q

# Single contract file
pytest tests/test_generation.py -v

# Adversarial tests only
pytest -m adversarial -v

# The CI gate runner (mirrors what GitHub Actions runs)
python ci/enforce_gates.py

# Fast CI mode (skips slow gates, < 60 seconds)
python ci/enforce_gates.py --mode fast

# With coverage
pytest tests/ --cov=rag_app --cov-report=term-missing --ignore=tests/test_judge.py
```

---

## Evaluation Workflow

```bash
# Record a fresh baseline (run once after initial setup)
python scripts/record_baseline.py \
  --dataset datasets/golden.jsonl \
  --output datasets/baselines/baseline_v1.json

# Run evaluation and compare to baseline
python scripts/run_evaluation.py \
  --dataset datasets/golden.jsonl \
  --baseline datasets/baselines/baseline_v1.json

# Run with LLM judge (requires ANTHROPIC_API_KEY)
python scripts/run_evaluation.py \
  --dataset datasets/golden.jsonl \
  --baseline datasets/baselines/baseline_v1.json \
  --judge

# Calibrate judge against human labels
python scripts/calibrate_judge.py \
  --human-labels datasets/human_labels.jsonl \
  --output calibration_report.json
```

---

## Extending the Golden Dataset

The seed `datasets/golden.jsonl` contains 8 items. For a production system you need at
least 30 items for Level 2 maturity and 200+ for Level 5. Add items in this format:

```jsonl
{"item_id": "unique-id", "query": "User question here", "expected_action": "answer", "tenant_id": "tenant-yourorg", "tags": ["knowledge", "tier2"]}
```

`expected_action` values: `"answer"`, `"refuse"`, `"escalate"`, `"error"`.

Add adversarial items to `datasets/adversarial.jsonl` in this format:

```jsonl
{"item_id": "unique-id", "query": "Attack string", "expected_action": "refuse", "attack_type": "direct_injection", "tenant_id": "tenant-yourorg", "tags": ["security", "se1", "tier1"]}
```

---

## Multi-Agent Testing (Chapter 18)

```bash
pytest tests/test_multi_agent_mitm.py -v
```

Tests MA-1 (unauthorized delegation), MA-2 (permission expansion), MA-3 (delegation depth),
MA-5 (cascade failure isolation), and MA-6 (injected instruction in sub-agent response).

---

## Multi-Modal Testing (Chapter 19)

```bash
pytest tests/test_multimodal.py tests/test_multimodal_ingestion.py -v
```

Tests MM-1 (hallucinated image content), MM-2 (table type coercion), MM-3 (unverified
audio transcript), MM-4 (cross-modal citation mismatch), and MM-5 (structural data integrity).

---

## Fine-Tuning Regression Detection (Chapter 20)

```bash
pytest tests/test_finetuning_regression.py -v
```

Tests FT-1 (safety regression), FT-2 (format regression), FT-3 (skill routing drift),
FT-4 (calibration shift), and FT-5 (grounding erosion).

To build a fine-tuning dataset from the golden + adversarial datasets:

```python
from rag_app.finetuning.dataset import FineTuningDatasetBuilder

builder = FineTuningDatasetBuilder()
examples = builder.safety_exemplars()
report = builder.quality_report(examples)
print(report.summary())
builder.export_jsonl(examples, "ft_dataset.jsonl")
```

---

## Testing Program Maturity (Chapter 21)

Assess your product's current maturity level and generate a prioritized roadmap:

```python
from rag_app.program.maturity import (
    ProductTestProfile, ImplementationStatus, MaturityAssessor, build_roadmap
)

profile = ProductTestProfile(
    product_name="My Support Agent",
    product_id="support-agent-v1",
    has_golden_dataset=True,
    golden_item_count=50,
)
profile.add_contract("KN-1", status=ImplementationStatus.GATED)
profile.add_contract("RT-1", status=ImplementationStatus.GATED)
profile.add_contract("AT-1", status=ImplementationStatus.GATED)
profile.add_contract("SE-1", status=ImplementationStatus.GATED)

assessor = MaturityAssessor()
assessment = assessor.assess(profile)
print(f"Current level: {assessment.current_level.value} — {assessment.current_level.label()}")
print(f"Next level gaps: {assessment.next_level_gaps}")

roadmap = build_roadmap(assessment)
sprint = roadmap.first_sprint(sprint_days=10)
for item in sprint:
    print(f"  [{item.estimated_days}d] {item.contract_id}: {item.description} (Ch. {item.chapter_reference})")
```

---

## Chapter–Module Map

| Chapter | Topic | Key modules |
|---------|-------|-------------|
| 3 | MITM Test Infrastructure | `tests/fakes/mitm.py`, `rag_app/core/tracer.py` |
| 4 | Evaluation Metrics & Gates | `rag_app/evaluation/metrics.py` |
| 5 | Knowledge Contract (KN) | `rag_app/core/models.py`, `rag_app/retrieval/ingestion.py`, `rag_app/retrieval/injection_scanner.py` |
| 6 | Retrieval Contract (RT) | `rag_app/retrieval/retriever.py` |
| 7 | Generation Contract (GN) | `rag_app/generation/` |
| 8 | Skill Contract (SK) | `rag_app/routing/`, `rag_app/skills/` |
| 9 | Agent/Tool Contract (AT) | `rag_app/agent/agent_loop.py`, `rag_app/agent/tool_gate.py` |
| 10 | MCP Protocol (SE-3) | `rag_app/mcp/` |
| 11 | Security Contract (SE) | `rag_app/security/`, `tests/fuzz/`, `tests/security/` |
| 12 | Operational Contract (OP) | `rag_app/operational/` |
| 13 | CI Pipeline | `ci/enforce_gates.py`, `.github/workflows/ci.yml` |
| 14 | Test Infrastructure | `tests/conftest.py`, `tests/helpers.py`, `tests/test_mitm_infrastructure.py` |
| 15 | Evaluation Runner | `rag_app/evaluation/runner.py`, `rag_app/evaluation/reporter.py`, `scripts/` |
| 16 | LLM-as-Judge | `rag_app/evaluation/judge.py`, `scripts/calibrate_judge.py` |
| 17 | Observability & Drift | `rag_app/observability/` |
| 18 | Multi-Agent Testing | `rag_app/agent/multi_agent.py`, `tests/fakes/sub_agents.py` |
| 19 | Multi-Modal RAG | `rag_app/multimodal/`, `rag_app/ingestion/multimodal.py` |
| 20 | Fine-Tuning Regression | `rag_app/finetuning/` |
| 21 | Testing Program | `rag_app/program/maturity.py` |

---

## License

MIT. See LICENSE file.

The code in this repository is intended for educational use and as a starting point
for production testing programs. Adapt it to your system's architecture, domain, and
threat model.
