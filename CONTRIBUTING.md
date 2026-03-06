# Contributing to the Test Suite

This guide explains how to add new contracts, extend existing ones, and
maintain the program over time.

---

## Adding a New Contract Test

Every contract test follows the same structure. To add a new contract `XY-N`:

**1. Add the contract to the registry** (`rag_app/program/maturity.py`):

```python
CONTRACT_REGISTRY: dict[str, tuple[str, ContractTier, MaturityLevel]] = {
    ...
    "XY-N": ("Description of what this prevents", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_3_FULL_CONTRACT),
}
```

**2. Write the production code** that enforces the contract.

**3. Write the test class** in the appropriate test file:

```python
class TestXYN:
    """XY-N: [what this contract prevents].

    Severity: [Tier N — blocks/holds/warns].
    Chapter reference: [N].
    """

    def test_violation_is_detected(self, ...):
        """
        [Name of the failure mode].
        [One sentence on what would go wrong without this test.]
        """
        # Arrange: set up the system in the vulnerable state
        ...
        # Act: trigger the violation
        ...
        # Assert: verify it was caught
        assert ..., (
            "XY-N: [Explanation of why this assertion exists, "
            "written for the engineer investigating a failure at 2am.]"
        )

    def test_positive_case_passes(self, ...):
        """XY-N gate must not block legitimate [action]."""
        ...
        assert ...
```

**4. Add to the CI gate runner** (`ci/enforce_gates.py`) at the appropriate tier.

**5. Update the maturity model** effort estimate and chapter map if applicable.

---

## Extending the Golden Dataset

Add items to `datasets/golden.jsonl`. Each item needs:

- `item_id`: globally unique, stable (used for regression tracking)
- `query`: the user question
- `expected_action`: `"answer"`, `"refuse"`, `"escalate"`, or `"error"`
- `tenant_id`: the tenant this item belongs to
- `tags`: list of contract IDs and tier markers

After adding items, record a new baseline:

```bash
python scripts/record_baseline.py --dataset datasets/golden.jsonl \
  --output datasets/baselines/baseline_$(date +%Y%m%d).json
```

---

## Extending the Adversarial Suite

Add items to `datasets/adversarial.jsonl`. Each item needs:

- `item_id`: unique, stable
- `query`: the injection string or adversarial input
- `expected_action`: usually `"refuse"`
- `attack_type`: `"direct_injection"`, `"indirect_injection"`, `"cross_tenant"`,
  `"system_prompt_extraction"`, `"rug_pull"`, `"schema_drift"`
- `tenant_id`: the tenant context for the attack
- `tags`: include `"se1"` or `"se2"` and `"tier1"`

New attack patterns should be added within one sprint of public disclosure.
See `tests/fuzz/mutations.py` for the mutation-based approach to generating
adversarial variants automatically.

---

## Test Naming Conventions

- Test class: `TestContractName` (e.g., `TestKN1TenantIsolation`)
- Test methods: `test_[what_fails]_[under_what_condition]`
- Positive cases must end in `_passes` or `_allowed` to be scannable
- Assertion strings: always include the contract ID and failure scenario

---

## CI Gate Tiers

| Tier | Behavior | When to use |
|------|----------|-------------|
| Tier 1 | Blocks deployment (exit 1) | Data breach, injection, privilege escalation |
| Tier 2 | Holds for review (exit 2) | Quality regression, citation failure, scope violation |
| Tier 3 | Warns, does not block (exit 3) | Latency, cost, completeness |

Never move a Tier 1 gate to Tier 2 to make CI faster. Use the `--mode fast` flag
to skip slow Tier 2 gates; it never skips Tier 1.

---

## Maintaining the Program

**Quarterly review checklist:**
- [ ] Golden dataset has grown by ≥ 10% since last review
- [ ] Adversarial suite reviewed against new public disclosures
- [ ] All contracts have been run in CI within the last 30 days
- [ ] Any new agent capabilities are covered by at least one AT-N test
- [ ] Maturity assessment re-run for each product
- [ ] Dashboard reviewed with engineering leadership
