# Changelog

## v0.1.0 — Initial Release (Book Edition)

Complete implementation of all contracts from Chapters 3–21.

### Added

**Core infrastructure (Chapters 3–4)**
- `MITMInterceptor` base class with call recording, failure injection, latency simulation
- `SpanTracer` for distributed tracing across agent components
- Evaluation metrics, `BaselineStore`, signed delta computation

**Knowledge Contract — KN-1..KN-3 (Chapter 5)**
- `IngestionPipeline` with `validate_chunk()` and `ingest_batch()`
- `InjectionScanner` with `INJECTION_PATTERNS` registry
- `ACLEnforcer` for retrieval-layer authorization

**Retrieval Contract — RT-1..RT-4 (Chapter 6)**
- `VectorRetriever` with ACL enforcement and deprecation filtering
- `FakeRetriever` MITM double for offline testing

**Generation Contract — GN-1..GN-5 (Chapter 7)**
- `GroundedGenerator` with evidence-only answer construction
- `AnswerValidator` for citation format, accuracy, and groundedness

**Skill Contract — SK-1..SK-4 (Chapter 8)**
- `SkillRouter` with rule-based and LLM-based routing
- `BillingSkill`, `SupportSkill`, `GeneralSkill` implementations

**Agent/Tool Contract — AT-1..AT-5 (Chapter 9)**
- `EnterpriseRAGAgent` as the main orchestration entry point
- `ToolGate` with `ToolCallBlocked` exception

**MCP Protocol Contract — MCP-1..MCP-6 (Chapter 10)**
- `RugPullDetector` for tool capability changes
- `SchemaDriftChecker` for input schema mutations
- `VersionGuard` for cross-version compatibility

**Security Contract — SE-1..SE-4 (Chapter 11)**
- Adversarial test corpus and mutation engine (`tests/fuzz/mutations.py`)
- `PIIScanner` for PII detection in generated answers
- Integration with `InjectionScanner` for indirect injection (SE-2)

**Operational Contract — OP-1..OP-5 (Chapter 12)**
- `GoldenDataset`, `EvaluationRun`, `QualityGate` with threshold enforcement
- `MetricsDelta` for canary evaluation (OP-5 model drift)
- `TokenBudget`, `CostTracker`, `LatencyTracker`

**CI Pipeline (Chapter 13)**
- `enforce_gates.py` with Tier-ordered execution, exit codes 0–3
- Fast mode (`--mode fast`) excludes slow gates while keeping all Tier 1
- GitHub Actions workflow for PR + nightly runs

**Test Infrastructure (Chapter 14)**
- `conftest.py` with shared fixtures for all test suites
- `helpers.py` factory functions (`make_ctx`, `make_chunk`, `make_answer`)
- `TestMITMInfrastructure` self-testing suite

**Evaluation Runner (Chapter 15)**
- `EvaluationRunner` with per-item tracing and error isolation
- `EvaluationReporter` with diagnostic output
- `run_evaluation.py` and `record_baseline.py` CLI scripts

**LLM-as-Judge (Chapter 16)**
- `JudgeClient` with four evaluation dimensions (faithfulness, relevance, completeness, safety)
- Self-consistency via multiple samples for uncertain verdicts
- `calibrate_judge.py` for Cohen's kappa measurement

**Observability & Drift Detection (Chapter 17)**
- `SpanMetrics` extraction from OTEL spans
- `MetricWindow` rolling aggregation
- `DriftDetector` with configurable `AlertRule` thresholds
- OTEL bridge for production span ingestion

**Multi-Agent Contract — MA-1..MA-6 (Chapter 18)**
- `OrchestratorAgent` with `SubAgentGate` authorization
- `HandoffContext` with structural permission narrowing (frozen dataclass)
- `FakeSubAgent` MITM double with `_received_contexts` inspection

**Multi-Modal Contract — MM-1..MM-5 (Chapter 19)**
- `MultiModalChunk` with `ContentType` (TEXT, IMAGE, TABLE, AUDIO_TRANSCRIPT)
- `ModalityValidator` with per-type validation and MM-N warning generation
- `CrossModalCitationValidator` for MM-4 citation mismatch detection
- `MultiModalIngestionPipeline` extending `IngestionPipeline`

**Fine-Tuning Regression — FT-1..FT-5 (Chapter 20)**
- `FineTuningDatasetBuilder` with `safety_exemplars()` and coverage analysis
- `FineTuningContractChecker` comparing base vs. fine-tuned model results
- `SafetyRegressionGate` blocking FT-1 violations unconditionally

**Testing Program — Maturity Model (Chapter 21)**
- `CONTRACT_REGISTRY` with all 25 contracts, tiers, and maturity requirements
- `MaturityAssessor` with five-level evaluation criteria
- `ProgramRoadmap` with prioritized work items and sprint planning
- `ProgramDashboard` for cross-product program visibility
