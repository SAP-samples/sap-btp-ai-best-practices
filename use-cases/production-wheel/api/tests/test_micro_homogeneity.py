"""Tests for Case 2: micro-level package volume & PCK homogeneity seeding, polish, and KPIs."""

from __future__ import annotations

from pathlib import Path

from production_wheel.candidates import CandidateMember, ProductionVersion
from production_wheel.candidates.generation import generate_candidate_pools
from production_wheel.constraints import compile_request
from production_wheel.homogeneity import HomogeneityPolicy, candidate_homogeneity_penalty, homogeneity_kpis
from production_wheel.result_bundle import build_result_bundle
from production_wheel.scenarios import CanonicalInputs, run_greenfield_frontier
from production_wheel.schemas import RunConfig, SolveRequest
from production_wheel.solution_validation import validate_solution


def _sefi_5000001_like_inputs() -> CanonicalInputs:
    """SEFI with 1.0 L (PCK_1000), 2.5 L (PCK_2500 / PCK_2501), and 4.5 L (PCK_4500) FINIs.

    With identical demands across two pairs of (1.0 L PCK_1000) and (2.5 L PCK_2500)
    FINIs under a coarse Y matrix, macro (coverage, J_CH) is tied between mixed
    groups {1L+2.5L, 1L+2.5L} and pure groups {1L+1L, 2.5L+2.5L}, plus a 4-FINI
    1.0 L cluster and a 2.5 L cluster with a tiny macro difference (< 0.5%).
    """
    members = (
        # Four 1.0 L PCK_1000 FINIs (sum = 4660 L)
        CandidateMember("M1_1L_A", "PL02", "5000001", frozenset({"L1"}), 1200.0, 450.0, 1.0, fixed_pv="PV1", fixed_lot_litres=3412.0, pck_code="PCK_1000"),
        CandidateMember("M2_1L_A", "PL02", "5000001", frozenset({"L1"}), 1170.0, 450.0, 1.0, fixed_pv="PV1", fixed_lot_litres=3412.0, pck_code="PCK_1000"),
        CandidateMember("M3_1L_A", "PL02", "5000001", frozenset({"L1"}), 1160.0, 450.0, 1.0, fixed_pv="PV1", fixed_lot_litres=3412.0, pck_code="PCK_1000"),
        CandidateMember("M4_1L_A", "PL02", "5000001", frozenset({"L1"}), 1130.0, 450.0, 1.0, fixed_pv="PV1", fixed_lot_litres=3412.0, pck_code="PCK_1000"),
        # Four 2.5 L PCK_2500 FINIs (sum = 4660 L, demands interleaved with 1.0 L FINIs)
        CandidateMember("M5_25L_B", "PL02", "5000001", frozenset({"L1"}), 1190.0, 450.0, 2.5, fixed_pv="PV1", fixed_lot_litres=3412.0, pck_code="PCK_2500"),
        CandidateMember("M6_25L_B", "PL02", "5000001", frozenset({"L1"}), 1180.0, 450.0, 2.5, fixed_pv="PV1", fixed_lot_litres=3412.0, pck_code="PCK_2500"),
        CandidateMember("M7_25L_B", "PL02", "5000001", frozenset({"L1"}), 1150.0, 450.0, 2.5, fixed_pv="PV1", fixed_lot_litres=3412.0, pck_code="PCK_2500"),
        CandidateMember("M8_25L_B", "PL02", "5000001", frozenset({"L1"}), 1140.0, 450.0, 2.5, fixed_pv="PV1", fixed_lot_litres=3412.0, pck_code="PCK_2500"),
    )
    versions = (
        ProductionVersion("PL02", "5000001", "PV3", 1004.0),
        ProductionVersion("PL02", "5000001", "PV1", 3412.0),
        ProductionVersion("PL02", "5000001", "PV2", 9523.0),
    )
    return CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)


def test_homogeneity_off_keeps_fingerprint_and_pool_unchanged():
    """Default mode='off' keeps structural_ruleset_fingerprint identical to legacy config."""
    cfg_default = RunConfig(coverage_mode="PARETO", matrix_mode="OFF")
    cfg_explicit_off = RunConfig(
        coverage_mode="PARETO",
        matrix_mode="OFF",
        homogeneity_policy=HomogeneityPolicy(mode="off"),
    )
    cfg_on = RunConfig(
        coverage_mode="PARETO",
        matrix_mode="OFF",
        homogeneity_policy=HomogeneityPolicy(mode="bounded_secondary", max_macro_degradation_pct=0.5),
    )
    assert cfg_default.structural_ruleset_fingerprint() == cfg_explicit_off.structural_ruleset_fingerprint()
    assert cfg_on.structural_ruleset_fingerprint() != cfg_default.structural_ruleset_fingerprint()


def test_homogeneity_bounded_polish_consolidates_volumes_within_macro_bound():
    """Bounded polish consolidates 1L and 2.5L clusters while keeping macro KPIs within <= 0.5%."""
    inputs = _sefi_5000001_like_inputs()
    # Cap group size at 4 so optimal grouping forms two 4-FINI groups (allowing pure {1L x4} + {2.5L x4}).
    base_cfg = {
        "coverage_mode": "PARETO",
        "matrix_mode": "OFF",
        "pv_mode": "OPTIMIZED",
        "group_size_overrides": [{"plant": "PL02", "sefi": "5000001", "maximum": 4}],
    }
    req_off = SolveRequest.model_validate({"config": {**base_cfg, "homogeneity_policy": {"mode": "off"}}})
    req_on = SolveRequest.model_validate({
        "config": {
            **base_cfg,
            "homogeneity_policy": {
                "mode": "bounded_secondary",
                "volume_weight": 1.0,
                "pck_weight": 0.35,
                "max_macro_degradation_pct": 0.5,
            },
        }
    })
    c_off = compile_request(req_off, inputs)
    c_on = compile_request(req_on, inputs)

    res_off = run_greenfield_frontier(
        c_off.inputs, c_off.config, point_count=4, block_option_count=4, per_block_total_seconds=10, block_worker_count=1
    )
    res_on = run_greenfield_frontier(
        c_on.inputs, c_on.config, point_count=4, block_option_count=4, per_block_total_seconds=10, block_worker_count=1
    )
    assert res_on.points and res_off.points

    # Verify polished points strictly improve homogeneity and consolidate the coverage anchor to 100% pure!
    def _mean_vol_pct(res, cfg):
        pcts = []
        for pt in res.points:
            val = validate_solution(pt.solve_result, inputs.members, res.pools, cfg, inputs.production_versions)
            assert val.is_valid
            pct = homogeneity_kpis(val.groups)["same_volume_multi_group_pct"]
            if pct is not None:
                pcts.append(pct)
        return pcts

    pcts_off = _mean_vol_pct(res_off, c_off.config)
    pcts_on = _mean_vol_pct(res_on, c_on.config)
    assert pcts_off and pcts_on
    assert sum(pcts_on) / len(pcts_on) > sum(pcts_off) / len(pcts_off)

    # Coverage anchor (minimum coverage, two 4-FINI groups) consolidates to 100% pure volume & PCK!
    anchor_on = min(res_on.points, key=lambda p: p.demand_weighted_mean_coverage_days)
    anchor_val = validate_solution(anchor_on.solve_result, inputs.members, res_on.pools, c_on.config, inputs.production_versions)
    assert anchor_val.is_valid
    anchor_kpis = homogeneity_kpis(anchor_val.groups)
    assert anchor_kpis["same_volume_multi_group_pct"] == 100.0
    assert anchor_kpis["same_pck_multi_group_pct"] == 100.0

    # Coverage anchor stays within <= 0.5% macro degradation of baseline!
    best_cov_off = min(p.demand_weighted_mean_coverage_days for p in res_off.points)
    best_cov_on = min(p.demand_weighted_mean_coverage_days for p in res_on.points)
    assert best_cov_on <= best_cov_off * 1.005 + 1e-6

    # Result bundle (including point_options lineage and new solutions KPI columns) validates 100%!
    bundle = build_result_bundle(res_on, inputs)
    assert bundle.metadata["integrity_valid"]
    assert any(row.get("same_volume_multi_group_pct") == 100.0 for row in bundle.tables["solutions"])
    assert any(row.get("same_pck_multi_group_pct") == 100.0 for row in bundle.tables["solutions"])


def test_homogeneity_polish_preserves_coupled_tank_constraints():
    """Polish pass on a coupled run never violates SelectionBound tank caps."""
    inputs = _sefi_5000001_like_inputs()
    tank_rule = {
        "kind": "selection_bound",
        "constraint_id": "SMALL_TANK_CAP",
        "scope": {"plant": "PL02"},
        "approval_status": "approved",
        "measure": {
            "op": "if",
            "args": [
                {"op": "lte", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": 1004}]},
                {"op": "field", "field": "group.batches_per_day"},
                {"op": "literal", "value": 0},
            ],
        },
        "upper": 0.02,
    }
    req = SolveRequest.model_validate({
        "config": {
            "coverage_mode": "PARETO",
            "matrix_mode": "OFF",
            "pv_mode": "OPTIMIZED",
            "group_size_overrides": [{"plant": "PL02", "sefi": "5000001", "maximum": 4}],
            "homogeneity_policy": {"mode": "bounded_secondary", "max_macro_degradation_pct": 1.0},
        },
        "constraints": [tank_rule],
    })
    compiled = compile_request(req, inputs)
    res = run_greenfield_frontier(
        compiled.inputs,
        compiled.config,
        point_count=3,
        block_option_count=3,
        per_block_total_seconds=10,
        block_worker_count=1,
        pool_transform=compiled.filter_pools,
    )
    assert res.points and not res.block_failures
    for point in res.points:
        val = validate_solution(point.solve_result, inputs.members, res.pools, compiled.config, inputs.production_versions)
        assert val.is_valid
    bundle = build_result_bundle(res, inputs)
    assert bundle.metadata["integrity_valid"]
