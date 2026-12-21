"""Tests for the native O(K) elastic/minimax UtilizationBalance rule kind."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from production_wheel.business_rules import selected_balance_diagnostics
from production_wheel.candidates import CandidateMember, ProductionVersion
from production_wheel.constraints import compile_request
from production_wheel.coupled.frontier import COUPLED_EXECUTION_MODE
from production_wheel.result_bundle import build_result_bundle
from production_wheel.rule_models import UtilizationBalance
from production_wheel.scenarios import CanonicalInputs, run_greenfield_frontier
from production_wheel.schemas import SolveRequest
from production_wheel.solution_validation import validate_solution


def _bucket_measure(lo: float, hi: float) -> dict:
    return {
        "op": "if",
        "args": [
            {
                "op": "and",
                "args": [
                    {"op": "gt", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": lo}]},
                    {"op": "lte", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": hi}]},
                ],
            },
            {"op": "field", "field": "group.batches_per_day"},
            {"op": "literal", "value": 0},
        ],
    }


def _two_tank_plant() -> CanonicalInputs:
    """Two SEFI blocks with small (100 L) and large (400 L) PVs."""
    members = (
        CandidateMember("S1", "P", "S", frozenset({"L1"}), 1000.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
        CandidateMember("S2", "P", "S", frozenset({"L1"}), 200.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
        CandidateMember("T1", "P", "T", frozenset({"L1"}), 1000.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
        CandidateMember("T2", "P", "T", frozenset({"L1"}), 200.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
    )
    versions = (
        ProductionVersion("P", "S", "PV1", 100.0),
        ProductionVersion("P", "S", "PV2", 400.0),
        ProductionVersion("P", "T", "PV1", 100.0),
        ProductionVersion("P", "T", "PV2", 400.0),
    )
    return CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)


def test_utilization_balance_schema_validation():
    """Requires >= 2 unique buckets and at least one of max_spread or max_utilization."""
    with pytest.raises(ValidationError):
        UtilizationBalance.model_validate({
            "constraint_id": "bad-no-target",
            "buckets": [
                {"label": "A", "measure": _bucket_measure(0, 100), "capacity": 1.0},
                {"label": "B", "measure": _bucket_measure(100, 500), "capacity": 1.0},
            ],
        })
    with pytest.raises(ValidationError):
        UtilizationBalance.model_validate({
            "constraint_id": "bad-dup-labels",
            "max_spread": 0.10,
            "buckets": [
                {"label": "A", "measure": _bucket_measure(0, 100), "capacity": 1.0},
                {"label": "A", "measure": _bucket_measure(100, 500), "capacity": 1.0},
            ],
        })


def test_soft_utilization_balance_never_crashes_on_tight_target_and_reports_slack():
    """When only one SEFI can use the large tank, soft +/-5pp balance succeeds at min achievable slack."""
    # Only block T has a 400 L PV; block S has only 100 L PV.
    # Set large tank capacity huge (10.0 lots/day) so large tank max util is tiny (~0.2%),
    # while small tank (cap 0.1 lots/day) has much higher util -> +/-5pp spread is impossible.
    members = (
        CandidateMember("S1", "P", "S", frozenset({"L1"}), 1000.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
        CandidateMember("S2", "P", "S", frozenset({"L1"}), 200.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
        CandidateMember("T1", "P", "T", frozenset({"L1"}), 1000.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
        CandidateMember("T2", "P", "T", frozenset({"L1"}), 200.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
    )
    versions = (
        ProductionVersion("P", "S", "PV1", 100.0),
        ProductionVersion("P", "T", "PV1", 100.0),
        ProductionVersion("P", "T", "PV2", 400.0),
    )
    inputs = CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)
    balance_rule = {
        "kind": "utilization_balance",
        "constraint_id": "BAL_SOFT",
        "scope": {"plant": "P"},
        "approval_status": "approved",
        "enforcement": "soft",
        "max_spread": 0.05,
        "elastic_tolerance": 0.01,
        "buckets": [
            {"label": "100L", "measure": _bucket_measure(0, 100), "capacity": 0.10},
            {"label": "400L", "measure": _bucket_measure(100, 500), "capacity": 10.0},
        ],
    }
    request = SolveRequest.model_validate({
        "config": {"coverage_mode": "PARETO", "matrix_mode": "OFF", "pv_mode": "OPTIMIZED"},
        "constraints": [balance_rule],
    })
    compiled = compile_request(request, inputs)
    result = run_greenfield_frontier(
        compiled.inputs,
        compiled.config,
        point_count=3,
        block_option_count=3,
        per_block_total_seconds=10,
        block_worker_count=1,
        pool_transform=compiled.filter_pools,
    )
    assert result.block_execution_mode == COUPLED_EXECUTION_MODE
    assert result.points and not result.block_failures
    # Block T should be pushed onto PV2 (400 L) to reduce 100 L tank utilization and minimize spread!
    for point in result.points:
        validation = validate_solution(
            point.solve_result, inputs.members, result.pools, compiled.config, inputs.production_versions
        )
        assert validation.is_valid
        assert any(issue.rule_id == "UTILIZATION_BALANCE_SOFT_SLACK" and issue.severity == "warning"
                   for issue in validation.issues)
        diags = selected_balance_diagnostics([s.candidate for s in point.selected], inputs.members, compiled.config)
        assert diags[0]["buckets"][1]["load"] > 0  # Large 400 L tank is actively utilized!
    bundle = build_result_bundle(result, inputs)
    assert bundle.metadata["integrity_valid"]


def test_hard_utilization_balance_enforces_peak_utilization_and_validates():
    """Hard utilization_balance with feasible max_utilization shifts load onto the large tank cleanly."""
    inputs = _two_tank_plant()
    # Both blocks have 100 L (load ~0.05/day each when grouped) and 400 L (load ~0.013/day).
    # Cap peak utilization at 0.80 with capacities (0.08, 0.08) -> small tank <= 0.064 lots/day,
    # forcing at least one block onto 400 L while staying strictly feasible!
    balance_rule = {
        "kind": "utilization_balance",
        "constraint_id": "PEAK_80",
        "scope": {"plant": "P"},
        "approval_status": "approved",
        "enforcement": "hard",
        "max_utilization": 0.80,
        "buckets": [
            {"label": "100L", "measure": _bucket_measure(0, 100), "capacity": 0.08},
            {"label": "400L", "measure": _bucket_measure(100, 500), "capacity": 0.08},
        ],
    }
    request = SolveRequest.model_validate({
        "config": {"coverage_mode": "PARETO", "matrix_mode": "OFF", "pv_mode": "OPTIMIZED"},
        "constraints": [balance_rule],
    })
    compiled = compile_request(request, inputs)
    result = run_greenfield_frontier(
        compiled.inputs,
        compiled.config,
        point_count=3,
        block_option_count=3,
        per_block_total_seconds=10,
        block_worker_count=1,
        pool_transform=compiled.filter_pools,
    )
    assert result.points and not result.block_failures
    for point in result.points:
        validation = validate_solution(
            point.solve_result, inputs.members, result.pools, compiled.config, inputs.production_versions
        )
        assert validation.is_valid
        diags = selected_balance_diagnostics([s.candidate for s in point.selected], inputs.members, compiled.config)
        assert diags[0]["achieved_peak"] <= 0.80 + 1e-6
        assert diags[0]["buckets"][1]["load"] > 0
