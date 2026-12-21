"""Tests for universal Tier-0 filling-RoC cap, missing-singleton routing, and GroupRule pre-check."""

from __future__ import annotations

from pathlib import Path

from production_wheel.candidates import CandidateMember, ProductionVersion, generate_candidate_pools
from production_wheel.coupled.frontier import build_coupled_frontier
from production_wheel.homogeneity import HomogeneityPolicy
from production_wheel.pareto import build_greenfield_frontier
from production_wheel.precheck import precheck_rules
from production_wheel.reporting import build_solution_groups_rows
from production_wheel.rule_models import Expression, GroupRule, RuleScope, SelectionBound
from production_wheel.runners import CycleStockPolicy
from production_wheel.scenarios import CanonicalInputs
from production_wheel.schemas import CoverageBasis, CoverageMode, MatrixMode, PVMode, RunConfig
from production_wheel.solution_validation import validate_solution


def _member(
    fini_id: str,
    sefi: str,
    demand: float,
    *,
    lines: tuple[str, ...] = ("L1",),
    volume: float = 1.0,
    pallet: float = 500.0,
    pck: str = "P1",
    plant: str = "PL01",
) -> CandidateMember:
    return CandidateMember(
        fini_id=fini_id,
        plant=plant,
        sefi=sefi,
        eligible_lines=frozenset(lines),
        demand_litres=demand,
        pallet_litres=pallet,
        package_volume=volume,
        pck_code=pck,
    )


def _enforced_config(**overrides) -> RunConfig:
    base = dict(
        coverage_mode=CoverageMode.PARETO,
        coverage_basis=CoverageBasis.BASE_GROUP,
        pv_mode=PVMode.OPTIMIZED,
        matrix_mode=MatrixMode.OFF,
        demand_days=80,
        productive_weeks=16,
        canonical_factor=0.9,
        cycle_stock_policy=CycleStockPolicy(
            mode="single",
            max_days=200,
            max_days_enforcement="filling_roc_with_exceptions",
        ),
    )
    base.update(overrides)
    return RunConfig(**base)


def test_filling_roc_cap_singleton_sefis():
    """Singleton SEFIs obey universal Tier 0: unavoidable is feasible, mixed PV picks <=200d, multi-FINI blocks >200d singletons."""
    # S_UNAVOID: 1 FINI, single PV 10000L (eff 9000L), demand 100L -> RoC = 7200d (unavoidable, E*=1).
    # S_MIXED: 1 FINI, PV1 4000L (eff 3600L, RoC=120d) vs PV2 10000L (eff 9000L, RoC=300d) -> must pick PV1 (E*=0).
    # S_MULTI: 2 FINIs, PV 4000L (eff 3600L): F3 demand 1000L (singleton 288d > 200), F4 demand 5000L (singleton 58d).
    # Together demand 6000L -> RoC = 48d <= 200. Even at lowest-J_CH operations anchor, must NOT split F3 as singleton!
    members = (
        _member("F1", "S_UNAVOID", 100.0),
        _member("F2", "S_MIXED", 2400.0),
        _member("F3", "S_MULTI", 1000.0),
        _member("F4", "S_MULTI", 5000.0),
    )
    versions = (
        ProductionVersion("PL01", "S_UNAVOID", "PV1", 10000.0),
        ProductionVersion("PL01", "S_MIXED", "PV1", 4000.0),
        ProductionVersion("PL01", "S_MIXED", "PV2", 10000.0),
        ProductionVersion("PL01", "S_MULTI", "PV1", 4000.0),
    )
    config = _enforced_config()
    pools = generate_candidate_pools(members, versions, config)
    frontier = build_greenfield_frontier(pools, members, config, point_count=5, minimum_point_count=2)
    assert frontier.points
    for point in frontier.points:
        by_sefi = {}
        for item in point.selected:
            by_sefi.setdefault(item.candidate.block_key[1], []).append(item)
        # S_UNAVOID is covered (E*=1)
        assert len(by_sefi["S_UNAVOID"]) == 1
        assert by_sefi["S_UNAVOID"][0].coefficients.exceeds_filling_roc_cap == 1
        # S_MIXED must pick PV1 (<=200d) across every frontier point (even operations anchor)
        assert by_sefi["S_MIXED"][0].candidate.pv_id == "PV1"
        assert by_sefi["S_MIXED"][0].coefficients.exceeds_filling_roc_cap == 0
        # S_MULTI must stay grouped together so F3 never exceeds 200d (0 exceeding groups!)
        assert all(it.coefficients.exceeds_filling_roc_cap == 0 for it in by_sefi["S_MULTI"])
        assert len(by_sefi["S_MULTI"]) == 1

        validation = validate_solution(point.solve_result, members, pools, config, versions)
        assert validation.is_valid
        rows = build_solution_groups_rows(validation.groups, point.solve_result, config)
        status_by_sefi = {r["sefi"]: r["filling_roc_exception_status"] for r in rows}
        assert status_by_sefi["S_UNAVOID"] == "unavoidable_singleton_pv"
        assert status_by_sefi["S_MIXED"] == "compliant"
        assert status_by_sefi["S_MULTI"] == "compliant"


def test_filling_roc_cap_exact_200_boundary_and_pre_pallet():
    """Exactly 200 days complies; 201 days exceeds; pallet-adjusted inventory RoC > 200d does NOT trigger violation."""
    # demand_days=80, canonical_factor=0.9, PV=1000L -> eff=900L.
    # Base RoC = 80 * 900 / demand = 72000 / demand.
    # demand = 360.0 -> RoC = 200.0 (exact 200 -> complies!), even with tiny pallet (5000L -> 0.2 pallets -> inventory RoC 1000d!).
    # demand = 358.0 -> RoC = 201.1 -> rounds to 201 (> 200 -> exceeds!).
    members = (
        _member("F_EXACT_200", "S_BOUNDARY", 360.0, pallet=5000.0),
        _member("F_201", "S_BOUNDARY", 358.0, pallet=5000.0),
    )
    versions = (ProductionVersion("PL01", "S_BOUNDARY", "PV1", 1000.0),)
    config = _enforced_config(coverage_basis=CoverageBasis.ADJUSTED_GROUP)
    pools = generate_candidate_pools(members, versions, config)
    from production_wheel.optimization.solver import precompute_coefficients

    cands = pools[0].candidates
    coeffs = precompute_coefficients(cands, members, config)
    by_members = {c.member_ids: coef for c, coef in zip(cands, coeffs)}
    assert by_members[("F_EXACT_200",)].wheel_roc_days == 200
    assert by_members[("F_EXACT_200",)].exceeds_filling_roc_cap == 0
    assert by_members[("F_EXACT_200",)].coverage_days > 200  # pallet-adjusted inventory > 200d is allowed!
    assert by_members[("F_201",)].wheel_roc_days == 201
    assert by_members[("F_201",)].exceeds_filling_roc_cap == 1
    assert by_members[("F_201", "F_EXACT_200")].wheel_roc_days == 100
    assert by_members[("F_201", "F_EXACT_200")].exceeds_filling_roc_cap == 0


def test_filling_roc_cap_group_a_min_groups_and_group_b_line_disjoint():
    """Group A (all together > 200d) takes minimum feasible groups; Group B (disjoint line) stays feasible and protects healthy FINIs."""
    # Group A (S_GA): 4 FINIs sharing L1, PV=10000L (eff=9000L), total demand=1000L -> all together RoC=720d > 200d.
    # Minimum feasible groups = 1 (all 4 together), even at operations anchor (which would otherwise prefer 4 singletons for 0 J_CH!).
    # Group B (S_GB): 3 FINIs, PV=4000L (eff=3600L).
    #   F_FAST (5000L, L1) + F_MED (1000L, L1): F_MED alone is 288d (>200d), together with F_FAST is 48d (<=200d).
    #   F_ISO (500L, L2 only): cannot group with L1 -> unavoidable 576d (E*=1).
    #   Healthy FINIs (F_FAST + F_MED) MUST stay grouped <=200d so total exceeding groups = 1 (not 2!).
    members = (
        _member("A1", "S_GA", 250.0, lines=("L1",)),
        _member("A2", "S_GA", 250.0, lines=("L1",)),
        _member("A3", "S_GA", 250.0, lines=("L1",)),
        _member("A4", "S_GA", 250.0, lines=("L1",)),
        _member("B_FAST", "S_GB", 5000.0, lines=("L1",)),
        _member("B_MED", "S_GB", 1000.0, lines=("L1",)),
        _member("B_ISO", "S_GB", 500.0, lines=("L2",)),
    )
    versions = (
        ProductionVersion("PL01", "S_GA", "PV1", 10000.0),
        ProductionVersion("PL01", "S_GB", "PV1", 4000.0),
    )
    config = _enforced_config()
    pools = generate_candidate_pools(members, versions, config)
    frontier = build_greenfield_frontier(pools, members, config, point_count=5, minimum_point_count=2)
    assert frontier.points
    for point in frontier.points:
        by_sefi = {}
        for item in point.selected:
            by_sefi.setdefault(item.candidate.block_key[1], []).append(item)
        # S_GA: strictly 1 group (minimum feasible groups = 1, never split into singletons!)
        assert len(by_sefi["S_GA"]) == 1
        assert len(by_sefi["S_GA"][0].candidate.member_ids) == 4
        # S_GB: exactly 1 exceeding group (B_ISO alone on L2), while B_FAST+B_MED stay together <= 200d!
        gb_exceeding = [it for it in by_sefi["S_GB"] if it.coefficients.exceeds_filling_roc_cap]
        assert len(gb_exceeding) == 1
        assert gb_exceeding[0].candidate.member_ids == ("B_ISO",)
        gb_ok = [it for it in by_sefi["S_GB"] if not it.coefficients.exceeds_filling_roc_cap]
        assert len(gb_ok) == 1
        assert gb_ok[0].candidate.member_ids == ("B_FAST", "B_MED")


def test_filling_roc_cap_group_b_eight_finis_cap7_and_runner_multiple():
    """8-FINI SEFI under cap 7 stays feasible with minimum exceeding groups; runner_multiple checks R*k."""
    # 8 FINIs all on L1, PV=6481L (eff=5832.9L), demand=391L each -> total=3128L (all-together=149d <= 200d).
    # Because cap=7, must split into 2 groups (7+1 -> 7 has RoC=170d <= 200d, 1 has RoC=1193d > 200d -> E*=1;
    # whereas 4+4 gives 298d + 298d -> 2 exceeding groups!). Tier 0 must choose E*=1 (7+1)!
    members = tuple(_member(f"M{i}", "S_8FINI", 391.0, lines=("L1",)) for i in range(1, 9))
    versions = (ProductionVersion("PL01", "S_8FINI", "PV1", 6481.0),)
    config = _enforced_config()
    pools = generate_candidate_pools(members, versions, config)
    frontier = build_greenfield_frontier(pools, members, config, point_count=4, minimum_point_count=1)
    assert frontier.points
    for point in frontier.points:
        exc = [it for it in point.selected if it.coefficients.exceeds_filling_roc_cap]
        ok = [it for it in point.selected if not it.coefficients.exceeds_filling_roc_cap]
        assert len(exc) == 1
        assert len(ok) == 1
        assert ok[0].coefficients.max_fini_filling_roc_days <= 200.0
        assert len(ok[0].candidate.member_ids) in (6, 7)

    # Also verify runner_multiple computes max_fini_filling_roc_days = max(R * k) cleanly.
    rm_members = (
        _member("FAST", "S_RM", 4000.0),
        _member("SLOW", "S_RM", 160.0),
    )
    rm_versions = (ProductionVersion("PL01", "S_RM", "PV1", 806.25 / 0.9),)
    rm_cfg = _enforced_config(
        cycle_stock_policy=CycleStockPolicy(
            mode="runner_multiple",
            max_days=200,
            max_days_enforcement="filling_roc_with_exceptions",
        )
    )
    rm_pools = generate_candidate_pools(rm_members, rm_versions, rm_cfg)
    from production_wheel.optimization.solver import strategy_candidates

    cands, coeffs = strategy_candidates(rm_pools[0].candidates, rm_members, rm_cfg)
    pair = [(c, cf) for c, cf in zip(cands, coeffs) if len(c.member_ids) == 2][0]
    assert pair[1].max_fini_filling_roc_days == float(pair[1].wheel_roc_days * pair[1].max_runner_multiple)
    assert pair[1].max_fini_filling_roc_days <= 200.0
    assert pair[1].exceeds_filling_roc_cap == 0


def test_filling_roc_cap_coupled_zone_constraints_and_homogeneity_polish():
    """Coupled frontier + homogeneity polish enforce Tier-0 filling-RoC cap jointly with hard zone capacities."""
    # Two SEFIs, each with PV_SMALL (1000L -> Zone D, cap 0.6 batches/week) and PV_LARGE (5000L -> Zone C, cap 10).
    # S1: 2 FINIs, demand 3000L + 3000L = 6000L -> PV_SMALL RoC=12d (0.417 b/w), PV_LARGE RoC=60d (0.083 b/w, <=200d!).
    # S2: 2 FINIs, demand 600L + 600L = 1200L -> PV_SMALL RoC=60d (0.083 b/w, <=200d), PV_LARGE RoC=300d (>200d!).
    # Zone D cap = 0.20 batches/week -> S1 MUST move to Zone C (still <=200d!), letting S2 stay in Zone D (<=200d!) -> global E* = 0!
    members = (
        _member("S1A", "S1", 3000.0, volume=1.0, pck="P1"),
        _member("S1B", "S1", 3000.0, volume=2.5, pck="P2"),
        _member("S2A", "S2", 600.0, volume=1.0, pck="P1"),
        _member("S2B", "S2", 600.0, volume=2.5, pck="P2"),
    )
    versions = (
        ProductionVersion("PL01", "S1", "PV_SMALL", 1000.0, nominal_lot_kg=1000.0),
        ProductionVersion("PL01", "S1", "PV_LARGE", 5000.0, nominal_lot_kg=5000.0),
        ProductionVersion("PL01", "S2", "PV_SMALL", 1000.0, nominal_lot_kg=1000.0),
        ProductionVersion("PL01", "S2", "PV_LARGE", 5000.0, nominal_lot_kg=5000.0),
    )
    zone_d_cap = SelectionBound(
        constraint_id="ZONE_D_CAP",
        scope=RuleScope(plant="PL01"),
        approval_status="approved",
        measure=Expression(
            op="if",
            args=(
                Expression(op="lte", args=(Expression(op="field", field="group.pv_lot_kg"), Expression(op="literal", value=2000))),
                Expression(op="field", field="group.batches_per_week"),
                Expression(op="literal", value=0.0),
            ),
        ),
        upper=0.20,
    )
    config = _enforced_config(
        business_rules=(zone_d_cap,),
        homogeneity_policy=HomogeneityPolicy(mode="bounded_secondary", max_macro_degradation_pct=5.0),
    )
    pools = generate_candidate_pools(members, versions, config)
    frontier = build_coupled_frontier(
        pools, members, config, point_count=5, block_option_count=5, minimum_point_count=2, block_worker_count=1
    )
    assert frontier.points
    for point in frontier.points:
        # Global E* == 0: no group exceeds 200d even after homogeneity polish (which might want to split mixed volumes!)
        assert all(it.coefficients.exceeds_filling_roc_cap == 0 for it in point.selected)
        zone_d_load = sum(
            it.coefficients.batches_per_week
            for it in point.selected
            if it.candidate.nominal_lot_kg is not None and it.candidate.nominal_lot_kg <= 2000
        )
        assert zone_d_load <= 0.20 + 1e-6


def test_missing_singleton_stays_per_block_not_joint():
    """A GroupRule removing singletons in multi-FINI blocks keeps per-block solving (no joint_candidate_master hijack)."""
    members = (
        _member("F1", "S1", 2000.0),
        _member("F2", "S1", 2000.0),
        _member("F3", "S2", 2000.0),
        _member("F4", "S2", 2000.0),
    )
    versions = (
        ProductionVersion("PL01", "S1", "PV1", 1000.0),
        ProductionVersion("PL01", "S2", "PV1", 1000.0),
    )
    no_singletons = GroupRule(
        constraint_id="NO_SINGLETONS",
        scope=RuleScope(plant="PL01"),
        approval_status="approved",
        assertion=Expression(op="gte", args=(Expression(op="field", field="group.size"), Expression(op="literal", value=2))),
    )
    config = RunConfig(
        coverage_mode=CoverageMode.PARETO,
        pv_mode=PVMode.OPTIMIZED,
        matrix_mode=MatrixMode.OFF,
        demand_days=80,
        productive_weeks=16,
        business_rules=(no_singletons,),
    )
    pools = generate_candidate_pools(members, versions, config)
    frontier = build_greenfield_frontier(pools, members, config, point_count=3, minimum_point_count=1)
    assert frontier.points
    assert frontier.block_execution_mode != "joint_candidate_master"


def test_precheck_catches_uncovered_group_rule_and_reports_filling_roc_summary():
    """precheck_rules catches blocking uncovered GroupRules and emits filling_roc_summary when native cap is enabled."""
    members = (
        _member("F1", "S_SING_OVER", 100.0),   # 1-FINI SEFI, RoC=7200d > 200d
        _member("F2", "S_MULTI_OK", 3000.0),
        _member("F3", "S_MULTI_OK", 3000.0),
    )
    versions = (
        ProductionVersion("PL01", "S_SING_OVER", "PV1", 10000.0),
        ProductionVersion("PL01", "S_MULTI_OK", "PV1", 4000.0),
    )
    inputs = CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)

    # 1. Hard GroupRule wheel_roc_days <= 200 without exceptions -> precheck MUST block!
    hard_200 = GroupRule(
        constraint_id="HARD_200",
        scope=RuleScope(plant="PL01"),
        approval_status="approved",
        assertion=Expression(op="lte", args=(Expression(op="field", field="group.wheel_roc_days"), Expression(op="literal", value=200))),
    )
    cfg_hard = RunConfig(
        coverage_mode=CoverageMode.PARETO,
        pv_mode=PVMode.OPTIMIZED,
        matrix_mode=MatrixMode.OFF,
        demand_days=80,
        productive_weeks=16,
        business_rules=(hard_200,),
    )
    res_hard = precheck_rules(inputs, cfg_hard)
    assert res_hard["applicable"] is True
    assert res_hard["status"] == "infeasible"
    assert res_hard["blocking"] is True
    assert any("S_SING_OVER" in err for err in res_hard["errors"])

    # 2. Native CycleStockPolicy enforcement -> precheck reports feasible + filling_roc_summary!
    cfg_native = _enforced_config()
    res_native = precheck_rules(inputs, cfg_native)
    assert res_native["applicable"] is True
    assert res_native["status"] == "feasible"
    assert res_native["blocking"] is False
    summary = res_native["filling_roc_summary"]
    assert summary is not None
    assert summary["singleton_sefis_unavoidable"] == 1
    assert summary["multi_fini_sefis_total"] == 1
