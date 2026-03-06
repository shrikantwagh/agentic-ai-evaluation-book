# ragtestbook — Makefile
# Convenience targets for common development workflows.

.PHONY: install install-dev test test-fast test-tier1 test-coverage \
        lint typecheck evaluate baseline ci clean

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

# ── Testing ──────────────────────────────────────────────────────────────────

test:
	pytest tests/ --ignore=tests/test_judge.py -q

test-fast:
	pytest tests/ -m "tier1" -q

test-tier1:
	pytest tests/test_knowledge.py tests/test_agent.py tests/security/ -m "tier1" -v

test-all:
	pytest tests/ -q

test-coverage:
	pytest tests/ --cov=rag_app --cov-report=term-missing \
	       --ignore=tests/test_judge.py -q

test-adversarial:
	pytest tests/security/test_adversarial.py -v

test-multiagent:
	pytest tests/test_multi_agent_mitm.py -v

test-multimodal:
	pytest tests/test_multimodal.py tests/test_multimodal_ingestion.py -v

test-finetuning:
	pytest tests/test_finetuning_regression.py -v

test-program:
	pytest tests/test_program_maturity.py -v

# ── CI Gate Runner ────────────────────────────────────────────────────────────

ci:
	python ci/enforce_gates.py

ci-fast:
	python ci/enforce_gates.py --mode fast

ci-tier1:
	python ci/enforce_gates.py --tier 1

# ── Evaluation ────────────────────────────────────────────────────────────────

baseline:
	python scripts/record_baseline.py \
	  --dataset datasets/golden.jsonl \
	  --output datasets/baselines/baseline_$$(date +%Y%m%d).json

evaluate:
	python scripts/run_evaluation.py \
	  --dataset datasets/golden.jsonl

evaluate-judge:
	ENABLE_LLM_JUDGE=true python scripts/run_evaluation.py \
	  --dataset datasets/golden.jsonl --judge

calibrate:
	python scripts/calibrate_judge.py

# ── Code Quality ─────────────────────────────────────────────────────────────

lint:
	ruff check rag_app/ tests/ ci/ scripts/

lint-fix:
	ruff check --fix rag_app/ tests/ ci/ scripts/

typecheck:
	mypy rag_app/ --ignore-missing-imports

# ── Cleanup ───────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .coverage htmlcov .mypy_cache
