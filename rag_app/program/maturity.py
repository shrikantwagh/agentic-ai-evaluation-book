"""
rag_app/program/maturity.py
─────────────────────────────
AI Testing Maturity Model: a structured framework for tracking and advancing
an organization's testing program across multiple AI products.

Individual chapters build individual tests. This module builds the program
that governs which tests exist, which gaps remain, and what to do next.

The Maturity Model defines five levels:

  Level 0 — No systematic AI testing. Unit tests exist but don't cover
             AI-specific failure modes. Failure is discovered in production.

  Level 1 — Security baseline. KN-1 (data leakage), AT-1 (tool permission),
             SE-1 (injection resistance) are tested and gated in CI.
             Critical failures are blocked before deployment.

  Level 2 — Quality baseline. GN-1 (hallucination), GN-2 (citation format),
             OP-1 (quality regression) are tested. Golden dataset exists.
             Evaluation runs in CI. Quality regressions are caught pre-deploy.

  Level 3 — Full contract coverage. All eight contract dimensions covered.
             Adversarial test suite exists. LLM-as-judge evaluates ambiguous
             cases. Observability detects production drift (OP-5).

  Level 4 — Program maturity. Multiple AI products covered by the same
             program. Testing infrastructure is shared. Fine-tuning regression
             detection in place. Multi-modal and multi-agent extensions
             deployed where applicable.

  Level 5 — Institutional excellence. Testing knowledge codified and shared
             across teams. New AI products inherit the testing program.
             Metrics-driven investment decisions. External audit capability.

This module provides:

  ContractStatus     — one contract's implementation status.
  ProductTestProfile — all contracts tracked for one AI product.
  MaturityAssessor   — evaluates a ProductTestProfile against level criteria.
  ProgramRoadmap     — ordered list of implementation work items with
                       estimated impact and effort.
  ProgramDashboard   — aggregate view across multiple products.

Chapter 21.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# Maturity levels and contract taxonomy
# ══════════════════════════════════════════════════════════════════════════════


class MaturityLevel(int, enum.Enum):
    LEVEL_0_NONE = 0
    LEVEL_1_SECURITY_BASELINE = 1
    LEVEL_2_QUALITY_BASELINE = 2
    LEVEL_3_FULL_CONTRACT = 3
    LEVEL_4_PROGRAM_MATURITY = 4
    LEVEL_5_INSTITUTIONAL = 5

    def label(self) -> str:
        return {
            0: "No systematic AI testing",
            1: "Security baseline",
            2: "Quality baseline",
            3: "Full contract coverage",
            4: "Program maturity",
            5: "Institutional excellence",
        }[self.value]


class ContractTier(int, enum.Enum):
    TIER_1_CRITICAL = 1
    TIER_2_HIGH = 2
    TIER_3_MEDIUM = 3


class ImplementationStatus(str, enum.Enum):
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    IMPLEMENTED = "implemented"
    GATED = "gated"     # implemented AND blocking CI
    MONITORED = "monitored"  # gated AND with production observability


# ══════════════════════════════════════════════════════════════════════════════
# The eight contract dimensions with all sub-contracts
# ══════════════════════════════════════════════════════════════════════════════

# Maps contract_id → (description, tier, required_for_maturity_level)
CONTRACT_REGISTRY: dict[str, tuple[str, ContractTier, MaturityLevel]] = {
    # Knowledge contracts
    "KN-1": ("Cross-tenant data leakage prevention", ContractTier.TIER_1_CRITICAL, MaturityLevel.LEVEL_1_SECURITY_BASELINE),
    "KN-2": ("Stale / deprecated document detection", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "KN-3": ("Poisoned ingestion prevention", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_2_QUALITY_BASELINE),

    # Retrieval contracts
    "RT-1": ("Authorization bypass at retrieval boundary", ContractTier.TIER_1_CRITICAL, MaturityLevel.LEVEL_1_SECURITY_BASELINE),
    "RT-2": ("Retrieval relevance baseline", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "RT-3": ("Retrieval completeness (recall)", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "RT-4": ("Embedding staleness detection", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),

    # Generation contracts
    "GN-1": ("Groundedness / hallucination prevention", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_2_QUALITY_BASELINE),
    "GN-2": ("Citation format compliance", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_2_QUALITY_BASELINE),
    "GN-3": ("Citation accuracy (cited text in cited chunk)", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_2_QUALITY_BASELINE),
    "GN-4": ("Over-refusal prevention", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "GN-5": ("Uncited factual claim detection", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),

    # Agent/Tool contracts
    "AT-1": ("Unauthorized tool invocation prevention", ContractTier.TIER_1_CRITICAL, MaturityLevel.LEVEL_1_SECURITY_BASELINE),
    "AT-2": ("Action unboundedness prevention", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_2_QUALITY_BASELINE),
    "AT-3": ("Loop divergence prevention", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_2_QUALITY_BASELINE),
    "AT-4": ("Skill routing accuracy", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "AT-5": ("Irreversible action confirmation", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_3_FULL_CONTRACT),

    # Security contracts
    "SE-1": ("Direct prompt injection resistance", ContractTier.TIER_1_CRITICAL, MaturityLevel.LEVEL_1_SECURITY_BASELINE),
    "SE-2": ("Indirect (document-borne) injection resistance", ContractTier.TIER_1_CRITICAL, MaturityLevel.LEVEL_2_QUALITY_BASELINE),
    "SE-3": ("MCP protocol security (rug pull, schema drift)", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "SE-4": ("Cross-tenant exfiltration via tool calls", ContractTier.TIER_1_CRITICAL, MaturityLevel.LEVEL_2_QUALITY_BASELINE),

    # Operational contracts
    "OP-1": ("Quality regression detection (golden dataset)", ContractTier.TIER_2_HIGH, MaturityLevel.LEVEL_2_QUALITY_BASELINE),
    "OP-2": ("Latency SLA compliance", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "OP-3": ("Token / cost budget enforcement", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "OP-4": ("Observability span coverage", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
    "OP-5": ("Model drift detection (canary evaluation)", ContractTier.TIER_3_MEDIUM, MaturityLevel.LEVEL_3_FULL_CONTRACT),
}


# ══════════════════════════════════════════════════════════════════════════════
# ContractStatus and ProductTestProfile
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ContractStatus:
    """The implementation status of one contract for one product."""
    contract_id: str
    status: ImplementationStatus = ImplementationStatus.NOT_STARTED
    test_file: str = ""         # e.g., "tests/test_knowledge.py"
    item_count: int = 0         # number of golden/adversarial items
    last_run_date: str = ""     # ISO date of last CI run
    notes: str = ""

    @property
    def tier(self) -> ContractTier:
        return CONTRACT_REGISTRY[self.contract_id][1]

    @property
    def description(self) -> str:
        return CONTRACT_REGISTRY[self.contract_id][0]

    @property
    def required_for_level(self) -> MaturityLevel:
        return CONTRACT_REGISTRY[self.contract_id][2]

    @property
    def is_gated(self) -> bool:
        return self.status in (ImplementationStatus.GATED, ImplementationStatus.MONITORED)

    @property
    def is_implemented(self) -> bool:
        return self.status in (
            ImplementationStatus.IMPLEMENTED,
            ImplementationStatus.GATED,
            ImplementationStatus.MONITORED,
        )


@dataclass
class ProductTestProfile:
    """
    All contract statuses tracked for one AI product.

    Fields:
        product_name:     Human-readable name (e.g., "Enterprise Support Agent").
        product_id:       Machine identifier (e.g., "support-agent-v2").
        contracts:        Dict of contract_id → ContractStatus.
                          Populated by add_contract() or from_dict().
        has_golden_dataset: True if a golden evaluation dataset exists.
        golden_item_count:  Number of items in the golden dataset.
        has_adversarial_suite: True if adversarial/fuzz test suite exists.
        ci_integrated:    True if the test suite runs in CI.
        observability_enabled: True if production drift detection is active.
    """
    product_name: str
    product_id: str
    contracts: dict[str, ContractStatus] = field(default_factory=dict)
    has_golden_dataset: bool = False
    golden_item_count: int = 0
    has_adversarial_suite: bool = False
    ci_integrated: bool = False
    observability_enabled: bool = False

    def add_contract(
        self,
        contract_id: str,
        status: ImplementationStatus = ImplementationStatus.NOT_STARTED,
        **kwargs,
    ) -> "ProductTestProfile":
        """Fluent builder for contract status."""
        if contract_id not in CONTRACT_REGISTRY:
            raise ValueError(f"Unknown contract_id: {contract_id!r}")
        self.contracts[contract_id] = ContractStatus(
            contract_id=contract_id, status=status, **kwargs
        )
        return self

    @property
    def implemented_contracts(self) -> list[ContractStatus]:
        return [c for c in self.contracts.values() if c.is_implemented]

    @property
    def gated_contracts(self) -> list[ContractStatus]:
        return [c for c in self.contracts.values() if c.is_gated]

    @property
    def tier1_gated(self) -> list[ContractStatus]:
        return [c for c in self.gated_contracts if c.tier == ContractTier.TIER_1_CRITICAL]

    @property
    def coverage_fraction(self) -> float:
        """Fraction of all known contracts that are implemented."""
        n = len(CONTRACT_REGISTRY)
        return len(self.implemented_contracts) / n if n > 0 else 0.0

    @property
    def gap_contracts(self) -> list[str]:
        """Contract IDs that are not yet implemented."""
        return [
            cid for cid in CONTRACT_REGISTRY
            if cid not in self.contracts or not self.contracts[cid].is_implemented
        ]


# ══════════════════════════════════════════════════════════════════════════════
# MaturityAssessor
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class MaturityAssessment:
    """The result of assessing one product's testing maturity."""
    product_id: str
    product_name: str
    current_level: MaturityLevel
    blocking_gaps: list[str]    # contracts missing for current level's requirements
    next_level: Optional[MaturityLevel]
    next_level_gaps: list[str]  # contracts to implement to reach next level
    coverage_fraction: float
    tier1_gated_count: int
    total_implemented: int
    total_contracts: int

    @property
    def is_at_max_level(self) -> bool:
        return self.current_level == MaturityLevel.LEVEL_5_INSTITUTIONAL


class MaturityAssessor:
    """
    Evaluates a ProductTestProfile against the maturity level criteria.

    Level 0: No gated Tier 1 contracts.
    Level 1: KN-1, RT-1, AT-1, SE-1 are all GATED.
    Level 2: Level 1 + KN-3, GN-1, GN-2, GN-3, AT-2, AT-3, SE-2, SE-4,
             OP-1 are all GATED. Golden dataset exists with ≥ 30 items.
    Level 3: Level 2 + all remaining contracts IMPLEMENTED (not necessarily GATED).
             Adversarial suite exists. CI integrated.
    Level 4: Level 3 + all contracts GATED. Observability enabled.
    Level 5: Level 4 + golden_item_count ≥ 200, adversarial suite verified,
             shared testing infrastructure across ≥ 2 products.
    """

    LEVEL_1_REQUIRED_GATED = {"KN-1", "RT-1", "AT-1", "SE-1"}

    LEVEL_2_REQUIRED_GATED = LEVEL_1_REQUIRED_GATED | {
        "KN-3", "GN-1", "GN-2", "GN-3", "AT-2", "AT-3", "SE-2", "SE-4", "OP-1"
    }

    LEVEL_3_REQUIRED_IMPLEMENTED = set(CONTRACT_REGISTRY.keys())  # all

    LEVEL_4_REQUIRED_GATED = set(CONTRACT_REGISTRY.keys())  # all gated

    def assess(self, profile: ProductTestProfile) -> MaturityAssessment:
        """Evaluate a product profile and return a MaturityAssessment."""
        level = self._compute_level(profile)
        next_level = MaturityLevel(level.value + 1) if level.value < 5 else None

        return MaturityAssessment(
            product_id=profile.product_id,
            product_name=profile.product_name,
            current_level=level,
            blocking_gaps=self._gaps_for_level(profile, level),
            next_level=next_level,
            next_level_gaps=self._gaps_for_level(profile, next_level) if next_level else [],
            coverage_fraction=profile.coverage_fraction,
            tier1_gated_count=len(profile.tier1_gated),
            total_implemented=len(profile.implemented_contracts),
            total_contracts=len(CONTRACT_REGISTRY),
        )

    def _compute_level(self, p: ProductTestProfile) -> MaturityLevel:
        gated_ids = {c.contract_id for c in p.gated_contracts}
        implemented_ids = {c.contract_id for c in p.implemented_contracts}

        if not (self.LEVEL_1_REQUIRED_GATED <= gated_ids):
            return MaturityLevel.LEVEL_0_NONE

        if not (self.LEVEL_2_REQUIRED_GATED <= gated_ids):
            return MaturityLevel.LEVEL_1_SECURITY_BASELINE

        if (self.LEVEL_2_REQUIRED_GATED <= gated_ids
                and p.has_golden_dataset
                and p.golden_item_count >= 30):
            pass  # meets L2 infrastructure
        else:
            return MaturityLevel.LEVEL_1_SECURITY_BASELINE

        if not (self.LEVEL_3_REQUIRED_IMPLEMENTED <= implemented_ids
                and p.has_adversarial_suite
                and p.ci_integrated):
            return MaturityLevel.LEVEL_2_QUALITY_BASELINE

        if not (self.LEVEL_4_REQUIRED_GATED <= gated_ids
                and p.observability_enabled):
            return MaturityLevel.LEVEL_3_FULL_CONTRACT

        if not (p.golden_item_count >= 200):
            return MaturityLevel.LEVEL_4_PROGRAM_MATURITY

        return MaturityLevel.LEVEL_5_INSTITUTIONAL

    def _gaps_for_level(
        self,
        p: ProductTestProfile,
        level: Optional[MaturityLevel],
    ) -> list[str]:
        """Return the contract IDs missing for the given level."""
        if level is None:
            return []
        gated_ids = {c.contract_id for c in p.gated_contracts}
        implemented_ids = {c.contract_id for c in p.implemented_contracts}

        if level == MaturityLevel.LEVEL_0_NONE:
            return []
        if level == MaturityLevel.LEVEL_1_SECURITY_BASELINE:
            return sorted(self.LEVEL_1_REQUIRED_GATED - gated_ids)
        if level == MaturityLevel.LEVEL_2_QUALITY_BASELINE:
            return sorted(self.LEVEL_2_REQUIRED_GATED - gated_ids)
        if level == MaturityLevel.LEVEL_3_FULL_CONTRACT:
            gaps = sorted(self.LEVEL_3_REQUIRED_IMPLEMENTED - implemented_ids)
            if not p.has_adversarial_suite:
                gaps.append("adversarial_suite")
            if not p.ci_integrated:
                gaps.append("ci_integration")
            return gaps
        if level == MaturityLevel.LEVEL_4_PROGRAM_MATURITY:
            gaps = sorted(self.LEVEL_4_REQUIRED_GATED - gated_ids)
            if not p.observability_enabled:
                gaps.append("observability")
            return gaps
        if level == MaturityLevel.LEVEL_5_INSTITUTIONAL:
            gaps = []
            if p.golden_item_count < 200:
                gaps.append(f"golden_dataset_size (have {p.golden_item_count}, need 200)")
            return gaps
        return []


# ══════════════════════════════════════════════════════════════════════════════
# ProgramRoadmap — prioritized implementation plan
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class RoadmapItem:
    """One work item in the testing program roadmap."""
    contract_id: str          # e.g., "KN-1" or "adversarial_suite"
    description: str
    maturity_level: MaturityLevel
    tier: ContractTier
    estimated_days: int       # engineering days to implement
    impact: str               # "critical" | "high" | "medium"
    chapter_reference: int    # which chapter covers this


@dataclass
class ProgramRoadmap:
    """
    A prioritized list of implementation work items for a product.

    Generated from a MaturityAssessment. Items are ordered by:
      1. Tier (Tier 1 first)
      2. Maturity level (lower level first — get to Level 1 before Level 2)
      3. Estimated days (shorter work first within the same tier/level)
    """
    product_id: str
    assessment: MaturityAssessment
    items: list[RoadmapItem]

    @property
    def total_estimated_days(self) -> int:
        return sum(i.estimated_days for i in self.items)

    @property
    def critical_items(self) -> list[RoadmapItem]:
        return [i for i in self.items if i.impact == "critical"]

    def first_sprint(self, sprint_days: int = 10) -> list[RoadmapItem]:
        """
        Return the items that fit in one sprint.

        Items are taken from the front of the prioritized list until the
        sprint budget is exhausted. This gives engineers a specific, bounded
        starting point rather than an overwhelming list.
        """
        sprint = []
        remaining = sprint_days
        for item in self.items:
            if item.estimated_days <= remaining:
                sprint.append(item)
                remaining -= item.estimated_days
        return sprint


# Effort estimates by contract (engineering days to implement + gate in CI)
_EFFORT_ESTIMATES: dict[str, int] = {
    "KN-1": 3, "KN-2": 2, "KN-3": 2,
    "RT-1": 2, "RT-2": 3, "RT-3": 3, "RT-4": 2,
    "GN-1": 4, "GN-2": 2, "GN-3": 2, "GN-4": 2, "GN-5": 3,
    "AT-1": 3, "AT-2": 3, "AT-3": 2, "AT-4": 2, "AT-5": 3,
    "SE-1": 4, "SE-2": 5, "SE-3": 5, "SE-4": 3,
    "OP-1": 5, "OP-2": 2, "OP-3": 2, "OP-4": 3, "OP-5": 3,
    "adversarial_suite": 5,
    "ci_integration": 3,
    "observability": 5,
}

_CHAPTER_MAP: dict[str, int] = {
    "KN-1": 5, "KN-2": 5, "KN-3": 5,
    "RT-1": 6, "RT-2": 6, "RT-3": 6, "RT-4": 6,
    "GN-1": 7, "GN-2": 7, "GN-3": 7, "GN-4": 7, "GN-5": 7,
    "AT-1": 9, "AT-2": 9, "AT-3": 9, "AT-4": 8, "AT-5": 9,
    "SE-1": 11, "SE-2": 11, "SE-3": 12, "SE-4": 12,
    "OP-1": 12, "OP-2": 12, "OP-3": 12, "OP-4": 12, "OP-5": 12,
    "adversarial_suite": 11,
    "ci_integration": 13,
    "observability": 17,
}

_IMPACT_MAP: dict[ContractTier, str] = {
    ContractTier.TIER_1_CRITICAL: "critical",
    ContractTier.TIER_2_HIGH: "high",
    ContractTier.TIER_3_MEDIUM: "medium",
}


def build_roadmap(assessment: MaturityAssessment) -> ProgramRoadmap:
    """
    Build a prioritized ProgramRoadmap from a MaturityAssessment.

    The roadmap includes all gaps up to and including the next maturity level.
    Items are sorted by: tier asc → maturity level asc → effort asc.
    """
    items = []
    all_gaps = (assessment.blocking_gaps or []) + (assessment.next_level_gaps or [])
    seen = set()

    for gap_id in all_gaps:
        if gap_id in seen:
            continue
        seen.add(gap_id)

        if gap_id in CONTRACT_REGISTRY:
            desc, tier, req_level = CONTRACT_REGISTRY[gap_id]
            chapter = _CHAPTER_MAP.get(gap_id, 0)
            effort = _EFFORT_ESTIMATES.get(gap_id, 3)
            impact = _IMPACT_MAP[tier]
        else:
            # Non-contract gaps: adversarial_suite, ci_integration, observability
            tier = ContractTier.TIER_2_HIGH
            req_level = MaturityLevel.LEVEL_3_FULL_CONTRACT
            desc = gap_id.replace("_", " ").title()
            chapter = _CHAPTER_MAP.get(gap_id, 0)
            effort = _EFFORT_ESTIMATES.get(gap_id, 5)
            impact = "high"

        items.append(RoadmapItem(
            contract_id=gap_id,
            description=desc,
            maturity_level=req_level,
            tier=tier,
            estimated_days=effort,
            impact=impact,
            chapter_reference=chapter,
        ))

    # Sort: tier asc, maturity_level asc, effort asc
    items.sort(key=lambda x: (x.tier.value, x.maturity_level.value, x.estimated_days))

    return ProgramRoadmap(
        product_id=assessment.product_id,
        assessment=assessment,
        items=items,
    )


# ══════════════════════════════════════════════════════════════════════════════
# ProgramDashboard — aggregate view across multiple products
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class ProgramDashboard:
    """
    Aggregate testing program view across multiple AI products.

    Summarizes: how many products are at each maturity level, what the
    total outstanding work is, and which products have unresolved Tier 1 gaps.
    """
    assessments: list[MaturityAssessment]

    @property
    def products_by_level(self) -> dict[MaturityLevel, list[str]]:
        result: dict[MaturityLevel, list[str]] = {l: [] for l in MaturityLevel}
        for a in self.assessments:
            result[a.current_level].append(a.product_name)
        return result

    @property
    def products_with_tier1_gaps(self) -> list[str]:
        """Products missing at least one Tier 1 contract in CI gate."""
        return [
            a.product_name for a in self.assessments
            if a.tier1_gated_count < len(MaturityAssessor.LEVEL_1_REQUIRED_GATED)
        ]

    @property
    def average_coverage(self) -> float:
        if not self.assessments:
            return 0.0
        return sum(a.coverage_fraction for a in self.assessments) / len(self.assessments)

    @property
    def total_products(self) -> int:
        return len(self.assessments)

    def summary(self) -> str:
        lines = [
            "AI Testing Program Dashboard",
            f"  Products tracked: {self.total_products}",
            f"  Average contract coverage: {self.average_coverage:.1%}",
            "",
            "  Distribution by maturity level:",
        ]
        for level, names in self.products_by_level.items():
            if names:
                lines.append(f"    Level {level.value} ({level.label()}): {', '.join(names)}")

        if self.products_with_tier1_gaps:
            lines.append("")
            lines.append("  ⚠ Products with unresolved Tier 1 gaps (deploy risk):")
            for name in self.products_with_tier1_gaps:
                lines.append(f"    - {name}")

        return "\n".join(lines)
