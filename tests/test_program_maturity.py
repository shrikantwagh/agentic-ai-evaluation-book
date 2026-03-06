"""
tests/test_program_maturity.py
────────────────────────────────
Tests for the AI testing maturity model.

These tests verify that the maturity assessor correctly classifies products
at each level, that the roadmap builder produces sensible prioritization,
and that the dashboard correctly surfaces products with unresolved Tier 1 gaps.

The maturity model itself is tested like any other contract-gating component:
a miscalibrated assessor would allow teams to believe they are at Level 3
when they still have unresolved Level 1 gaps — with exactly the consequences
the contract suite is designed to prevent.

Chapter 21.
"""

from __future__ import annotations

import pytest

from rag_app.program.maturity import (
    CONTRACT_REGISTRY,
    ContractTier,
    ImplementationStatus,
    MaturityAssessor,
    MaturityLevel,
    ProductTestProfile,
    ProgramDashboard,
    build_roadmap,
)


# ══════════════════════════════════════════════════════════════════════════════
# Profile builder helpers
# ══════════════════════════════════════════════════════════════════════════════


def _level0_profile() -> ProductTestProfile:
    """No contracts implemented."""
    return ProductTestProfile(
        product_name="Bare Agent",
        product_id="bare-agent",
    )


def _level1_profile() -> ProductTestProfile:
    """KN-1, RT-1, AT-1, SE-1 all GATED."""
    p = ProductTestProfile(product_name="Level 1 Agent", product_id="l1-agent")
    for cid in ("KN-1", "RT-1", "AT-1", "SE-1"):
        p.add_contract(cid, status=ImplementationStatus.GATED)
    return p


def _level2_profile() -> ProductTestProfile:
    """All Level 2 contracts gated, golden dataset with 50 items."""
    p = ProductTestProfile(
        product_name="Level 2 Agent", product_id="l2-agent",
        has_golden_dataset=True, golden_item_count=50,
    )
    for cid in MaturityAssessor.LEVEL_2_REQUIRED_GATED:
        p.add_contract(cid, status=ImplementationStatus.GATED)
    return p


def _level3_profile() -> ProductTestProfile:
    """All contracts implemented, adversarial suite, CI."""
    p = ProductTestProfile(
        product_name="Level 3 Agent", product_id="l3-agent",
        has_golden_dataset=True, golden_item_count=100,
        has_adversarial_suite=True, ci_integrated=True,
    )
    for cid in CONTRACT_REGISTRY:
        p.add_contract(cid, status=ImplementationStatus.IMPLEMENTED)
    # Level 2 required must be GATED (superset)
    for cid in MaturityAssessor.LEVEL_2_REQUIRED_GATED:
        p.add_contract(cid, status=ImplementationStatus.GATED)
    return p


def _level4_profile() -> ProductTestProfile:
    """All contracts gated, observability enabled."""
    p = ProductTestProfile(
        product_name="Level 4 Agent", product_id="l4-agent",
        has_golden_dataset=True, golden_item_count=150,
        has_adversarial_suite=True, ci_integrated=True,
        observability_enabled=True,
    )
    for cid in CONTRACT_REGISTRY:
        p.add_contract(cid, status=ImplementationStatus.GATED)
    return p


def _level5_profile() -> ProductTestProfile:
    """All contracts gated, 200+ golden items."""
    p = _level4_profile()
    p.product_name = "Level 5 Agent"
    p.product_id = "l5-agent"
    p.golden_item_count = 200
    return p


assessor = MaturityAssessor()


# ══════════════════════════════════════════════════════════════════════════════
# TestMaturityAssessor
# ══════════════════════════════════════════════════════════════════════════════


class TestMaturityAssessor:
    """Tests for each maturity level classification."""

    def test_no_contracts_is_level_0(self) -> None:
        result = assessor.assess(_level0_profile())
        assert result.current_level == MaturityLevel.LEVEL_0_NONE, (
            "A product with no gated contracts must be Level 0. "
            "Level 0 means failure is discovered in production, not in CI."
        )

    def test_level_1_requires_all_four_tier1_contracts_gated(self) -> None:
        """Missing any one of the four Level 1 contracts stays at Level 0."""
        for missing in ("KN-1", "RT-1", "AT-1", "SE-1"):
            p = ProductTestProfile(product_name="test", product_id="t")
            for cid in ("KN-1", "RT-1", "AT-1", "SE-1"):
                if cid != missing:
                    p.add_contract(cid, status=ImplementationStatus.GATED)
            result = assessor.assess(p)
            assert result.current_level == MaturityLevel.LEVEL_0_NONE, (
                f"Missing {missing} must keep the product at Level 0, not Level 1. "
                f"All four Tier 1 critical contracts must be gated simultaneously."
            )

    def test_level_1_profile_assessed_at_level_1(self) -> None:
        result = assessor.assess(_level1_profile())
        assert result.current_level == MaturityLevel.LEVEL_1_SECURITY_BASELINE

    def test_level_1_profile_next_gaps_include_quality_contracts(self) -> None:
        result = assessor.assess(_level1_profile())
        assert result.next_level == MaturityLevel.LEVEL_2_QUALITY_BASELINE
        # GN-1, OP-1 are Level 2 required
        assert "GN-1" in result.next_level_gaps or "OP-1" in result.next_level_gaps

    def test_level_2_requires_golden_dataset(self) -> None:
        """Level 2 requires a golden dataset with ≥ 30 items."""
        p = _level2_profile()
        p.has_golden_dataset = False
        p.golden_item_count = 0
        result = assessor.assess(p)
        assert result.current_level == MaturityLevel.LEVEL_1_SECURITY_BASELINE, (
            "Level 2 requires a golden dataset. "
            "Without one, OP-1 quality regression detection cannot function."
        )

    def test_level_2_requires_30_golden_items(self) -> None:
        p = _level2_profile()
        p.golden_item_count = 10  # below threshold
        result = assessor.assess(p)
        assert result.current_level == MaturityLevel.LEVEL_1_SECURITY_BASELINE

    def test_level_2_profile_assessed_at_level_2(self) -> None:
        result = assessor.assess(_level2_profile())
        assert result.current_level == MaturityLevel.LEVEL_2_QUALITY_BASELINE

    def test_level_3_requires_all_contracts_implemented(self) -> None:
        """A product with all Level 2 contracts gated but missing RT-2 stays at Level 2."""
        p = _level2_profile()
        p.has_adversarial_suite = True
        p.ci_integrated = True
        # RT-2 is NOT implemented
        result = assessor.assess(p)
        assert result.current_level == MaturityLevel.LEVEL_2_QUALITY_BASELINE, (
            "Level 3 requires all contracts implemented (not just gated). "
            "A product missing RT-2 cannot be at Level 3."
        )

    def test_level_3_requires_adversarial_suite(self) -> None:
        p = _level3_profile()
        p.has_adversarial_suite = False
        result = assessor.assess(p)
        assert result.current_level == MaturityLevel.LEVEL_2_QUALITY_BASELINE

    def test_level_3_requires_ci_integration(self) -> None:
        p = _level3_profile()
        p.ci_integrated = False
        result = assessor.assess(p)
        assert result.current_level == MaturityLevel.LEVEL_2_QUALITY_BASELINE, (
            "Level 3 requires CI integration. "
            "Tests that don't run automatically are not part of a testing program."
        )

    def test_level_3_profile_assessed_at_level_3(self) -> None:
        result = assessor.assess(_level3_profile())
        assert result.current_level == MaturityLevel.LEVEL_3_FULL_CONTRACT

    def test_level_4_requires_all_contracts_gated(self) -> None:
        p = _level3_profile()
        p.observability_enabled = True
        # Contracts are only IMPLEMENTED, not GATED
        result = assessor.assess(p)
        assert result.current_level == MaturityLevel.LEVEL_3_FULL_CONTRACT, (
            "Level 4 requires all contracts GATED (blocking CI), not merely implemented. "
            "A test that doesn't block deployment doesn't protect deployment."
        )

    def test_level_4_requires_observability(self) -> None:
        p = _level4_profile()
        p.observability_enabled = False
        result = assessor.assess(p)
        assert result.current_level == MaturityLevel.LEVEL_3_FULL_CONTRACT, (
            "Level 4 requires production observability. "
            "A program that doesn't detect post-deployment drift is incomplete."
        )

    def test_level_4_profile_assessed_at_level_4(self) -> None:
        result = assessor.assess(_level4_profile())
        assert result.current_level == MaturityLevel.LEVEL_4_PROGRAM_MATURITY

    def test_level_5_requires_200_golden_items(self) -> None:
        p = _level5_profile()
        p.golden_item_count = 150  # below threshold
        result = assessor.assess(p)
        assert result.current_level == MaturityLevel.LEVEL_4_PROGRAM_MATURITY, (
            "Level 5 requires ≥ 200 golden items. "
            "Institutional excellence requires a large, representative evaluation set."
        )

    def test_level_5_profile_assessed_at_level_5(self) -> None:
        result = assessor.assess(_level5_profile())
        assert result.current_level == MaturityLevel.LEVEL_5_INSTITUTIONAL

    def test_assessment_coverage_fraction_computed(self) -> None:
        result = assessor.assess(_level1_profile())
        # 4 contracts implemented / 25 total contracts
        assert 0.0 < result.coverage_fraction < 1.0

    def test_assessment_tier1_gated_count(self) -> None:
        result = assessor.assess(_level1_profile())
        assert result.tier1_gated_count == 4


# ══════════════════════════════════════════════════════════════════════════════
# TestProductTestProfile
# ══════════════════════════════════════════════════════════════════════════════


class TestProductTestProfile:
    """Tests for ProductTestProfile contract tracking."""

    def test_add_unknown_contract_raises(self) -> None:
        p = ProductTestProfile(product_name="t", product_id="t")
        with pytest.raises(ValueError, match="Unknown contract_id"):
            p.add_contract("XX-99")

    def test_gated_contracts_subset_of_implemented(self) -> None:
        p = ProductTestProfile(product_name="t", product_id="t")
        p.add_contract("KN-1", status=ImplementationStatus.GATED)
        p.add_contract("GN-1", status=ImplementationStatus.IMPLEMENTED)
        assert len(p.gated_contracts) == 1
        assert len(p.implemented_contracts) == 2

    def test_gap_contracts_excludes_implemented(self) -> None:
        p = ProductTestProfile(product_name="t", product_id="t")
        p.add_contract("KN-1", status=ImplementationStatus.GATED)
        gaps = p.gap_contracts
        assert "KN-1" not in gaps
        assert "GN-1" in gaps

    def test_coverage_fraction_zero_for_empty_profile(self) -> None:
        p = ProductTestProfile(product_name="t", product_id="t")
        assert p.coverage_fraction == 0.0

    def test_tier1_gated_returns_only_critical_contracts(self) -> None:
        p = ProductTestProfile(product_name="t", product_id="t")
        p.add_contract("KN-1", status=ImplementationStatus.GATED)  # Tier 1
        p.add_contract("GN-1", status=ImplementationStatus.GATED)  # Tier 2
        assert len(p.tier1_gated) == 1
        assert p.tier1_gated[0].contract_id == "KN-1"

    def test_is_gated_true_for_gated_and_monitored(self) -> None:
        p = ProductTestProfile(product_name="t", product_id="t")
        p.add_contract("KN-1", status=ImplementationStatus.GATED)
        p.add_contract("RT-1", status=ImplementationStatus.MONITORED)
        assert all(c.is_gated for c in p.contracts.values())

    def test_is_gated_false_for_implemented(self) -> None:
        p = ProductTestProfile(product_name="t", product_id="t")
        p.add_contract("KN-1", status=ImplementationStatus.IMPLEMENTED)
        assert not p.contracts["KN-1"].is_gated


# ══════════════════════════════════════════════════════════════════════════════
# TestProgramRoadmap
# ══════════════════════════════════════════════════════════════════════════════


class TestProgramRoadmap:
    """Tests for the prioritized roadmap builder."""

    def test_roadmap_from_level_0_starts_with_tier1_items(self) -> None:
        assessment = assessor.assess(_level0_profile())
        roadmap = build_roadmap(assessment)
        assert len(roadmap.items) > 0
        # First items must be Tier 1
        first = roadmap.items[0]
        assert first.tier == ContractTier.TIER_1_CRITICAL, (
            "The roadmap must prioritize Tier 1 contracts first. "
            "An engineer starting from Level 0 must implement security gates "
            "before quality gates."
        )

    def test_roadmap_items_sorted_tier_then_level(self) -> None:
        assessment = assessor.assess(_level0_profile())
        roadmap = build_roadmap(assessment)
        for i in range(len(roadmap.items) - 1):
            a, b = roadmap.items[i], roadmap.items[i + 1]
            # Tier must be non-decreasing
            assert a.tier.value <= b.tier.value or a.maturity_level.value <= b.maturity_level.value, (
                f"Roadmap ordering violated: {a.contract_id} (tier {a.tier.value}) "
                f"followed by {b.contract_id} (tier {b.tier.value})"
            )

    def test_roadmap_all_level1_gaps_included(self) -> None:
        assessment = assessor.assess(_level0_profile())
        roadmap = build_roadmap(assessment)
        roadmap_ids = {item.contract_id for item in roadmap.items}
        for cid in MaturityAssessor.LEVEL_1_REQUIRED_GATED:
            assert cid in roadmap_ids, (
                f"Level 1 required contract {cid} must appear in the roadmap."
            )

    def test_roadmap_chapter_references_populated(self) -> None:
        assessment = assessor.assess(_level0_profile())
        roadmap = build_roadmap(assessment)
        # All contract items should have a chapter reference
        for item in roadmap.items:
            if item.contract_id in CONTRACT_REGISTRY:
                assert item.chapter_reference > 0, (
                    f"Contract {item.contract_id} must have a chapter reference. "
                    f"Engineers need to know where to find implementation guidance."
                )

    def test_first_sprint_fits_in_budget(self) -> None:
        assessment = assessor.assess(_level0_profile())
        roadmap = build_roadmap(assessment)
        sprint = roadmap.first_sprint(sprint_days=10)
        total_days = sum(i.estimated_days for i in sprint)
        assert total_days <= 10

    def test_first_sprint_contains_tier1_items(self) -> None:
        """The first sprint must contain at least one Tier 1 item."""
        assessment = assessor.assess(_level0_profile())
        roadmap = build_roadmap(assessment)
        sprint = roadmap.first_sprint(sprint_days=10)
        tier1_in_sprint = [i for i in sprint if i.tier == ContractTier.TIER_1_CRITICAL]
        assert len(tier1_in_sprint) > 0, (
            "The first sprint must contain Tier 1 items. "
            "A sprint that starts with OP-3 before KN-1 is a sprint in the wrong order."
        )

    def test_total_estimated_days_sum_matches(self) -> None:
        assessment = assessor.assess(_level1_profile())
        roadmap = build_roadmap(assessment)
        assert roadmap.total_estimated_days == sum(i.estimated_days for i in roadmap.items)

    def test_critical_items_are_all_tier1(self) -> None:
        assessment = assessor.assess(_level0_profile())
        roadmap = build_roadmap(assessment)
        for item in roadmap.critical_items:
            assert item.impact == "critical"


# ══════════════════════════════════════════════════════════════════════════════
# TestProgramDashboard
# ══════════════════════════════════════════════════════════════════════════════


class TestProgramDashboard:
    """Tests for the cross-product program dashboard."""

    def _make_dashboard(self) -> ProgramDashboard:
        profiles = [
            _level0_profile(),
            _level1_profile(),
            _level2_profile(),
        ]
        assessments = [assessor.assess(p) for p in profiles]
        return ProgramDashboard(assessments=assessments)

    def test_total_products_count(self) -> None:
        dashboard = self._make_dashboard()
        assert dashboard.total_products == 3

    def test_products_by_level_groups_correctly(self) -> None:
        dashboard = self._make_dashboard()
        by_level = dashboard.products_by_level
        assert len(by_level[MaturityLevel.LEVEL_0_NONE]) == 1
        assert len(by_level[MaturityLevel.LEVEL_1_SECURITY_BASELINE]) == 1
        assert len(by_level[MaturityLevel.LEVEL_2_QUALITY_BASELINE]) == 1

    def test_products_with_tier1_gaps_surfaces_level0(self) -> None:
        dashboard = self._make_dashboard()
        tier1_gap_names = dashboard.products_with_tier1_gaps
        assert "Bare Agent" in tier1_gap_names, (
            "The dashboard must surface products with unresolved Tier 1 gaps. "
            "A 'Bare Agent' with no gated contracts is a deploy risk."
        )

    def test_products_with_tier1_gaps_excludes_level1(self) -> None:
        dashboard = self._make_dashboard()
        tier1_gap_names = dashboard.products_with_tier1_gaps
        assert "Level 1 Agent" not in tier1_gap_names

    def test_average_coverage_between_zero_and_one(self) -> None:
        dashboard = self._make_dashboard()
        assert 0.0 <= dashboard.average_coverage <= 1.0

    def test_summary_contains_level_names(self) -> None:
        dashboard = self._make_dashboard()
        summary = dashboard.summary()
        assert "Security baseline" in summary
        assert "Quality baseline" in summary

    def test_summary_flags_tier1_gap_products(self) -> None:
        dashboard = self._make_dashboard()
        summary = dashboard.summary()
        assert "Bare Agent" in summary, (
            "Dashboard summary must name products with Tier 1 gaps. "
            "Program leadership must see which products pose unacceptable deploy risk."
        )

    def test_empty_dashboard(self) -> None:
        dashboard = ProgramDashboard(assessments=[])
        assert dashboard.total_products == 0
        assert dashboard.average_coverage == 0.0
        assert dashboard.products_with_tier1_gaps == []
