"""Tests for vectorized rule evaluation parity, missing-field semantics, and cumulative per-block budget."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from production_wheel.business_rules import block_rule_loads, is_vectorizable_group_expr, linear_rows
from production_wheel.candidates import CandidateMember, ProductionVersion
from production_wheel.candidates.generation import generate_candidate_pools
from production_wheel.constraints import compile_request
from production_wheel.optimization.solver import _eligible_candidates, strategy_candidates
from production_wheel.pareto import _build_one_greenfield_block_options, build_greenfield_block_options
from production_wheel.scenarios import CanonicalInputs
from production_wheel.schemas import SolveRequest


def _sample_inputs() -> CanonicalInputs:
    members = (
        CandidateMember("F1", "P", "S", frozenset({"L1"}), 1200.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
        CandidateMember("F2", "P", "S", frozenset({"L1"}), 300.0, 20.0, 2.5, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="B"),
        CandidateMember("F3", "P", "S", frozenset({"L1"}), 600.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0, pck_code="A"),
    )
    versions = (
        ProductionVersion("P", "S", "PV1", 100.0, nominal_lot_kg=120.0),
        ProductionVersion("P", "S", "PV2", 400.0, nominal_lot_kg=480.0),
    )
    return CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)


def test_vectorized_rule_loads_match_legacy_ast_to_1e10():
    """Vectorized NumPy evaluation agrees with legacy facts()+evaluate() to 1e-10 across all rule shapes."""
    inputs = _sample_inputs()
    tank_small = {
        "op": "if",
        "args": [
            {"op": "lte", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": 100}]},
            {"op": "field", "field": "group.batches_per_day"},
            {"op": "literal", "value": 0},
        ],
    }
    tank_large_kg = {
        "op": "if",
        "args": [
            {"op": "gt", "args": [{"op": "field", "field": "group.pv_lot_kg"}, {"op": "literal", "value": 200}]},
            {"op": "field", "field": "group.batches_per_week"},
            {"op": "literal", "value": 0},
        ],
    }
    batch_share = {
        "op": "mul",
        "args": [
            {"op": "field", "field": "group.batch_count"},
            {
                "op": "if",
                "args": [
                    {"op": "gte", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": 400}]},
                    {"op": "literal", "value": 0.5},
                    {"op": "literal", "value": -0.5},
                ],
            },
        ],
    }
    member_fallback = {
        "op": "if",
        "args": [
            {"op": "eq", "args": [{"op": "distinct", "args": [{"op": "field", "field": "member.volume"}]}, {"op": "literal", "value": 1}]},
            {"op": "field", "field": "group.batches_per_day"},
            {"op": "literal", "value": 0},
        ],
    }
    rules = [
        {"kind": "selection_bound", "constraint_id": "r1", "approval_status": "approved", "measure": tank_small, "upper": 5.0},
        {"kind": "selection_bound", "constraint_id": "r2", "approval_status": "approved", "measure": tank_large_kg, "upper": 5.0},
        {"kind": "selection_bound", "constraint_id": "r3", "approval_status": "approved", "measure": batch_share, "lower": -100.0},
        {"kind": "selection_bound", "constraint_id": "r4_mem", "approval_status": "approved", "measure": member_fallback, "upper": 5.0},
    ]
    req = SolveRequest.model_validate({
        "config": {"coverage_mode": "PARETO", "matrix_mode": "OFF", "pv_mode": "OPTIMIZED"},
        "constraints": rules,
    })
    compiled = compile_request(req, inputs)
    pools = generate_candidate_pools(compiled.inputs.members, compiled.inputs.production_versions, compiled.config)
    cands, coeffs = strategy_candidates(_eligible_candidates(pools, compiled.config), compiled.inputs.members, compiled.config)

    # First 3 rules are vectorizable; 4th uses member.volume -> automatic fallback!
    assert [is_vectorizable_group_expr(r.measure) for r in compiled.config.business_rules] == [True, True, True, False]

    fast_loads = block_rule_loads(cands, coeffs, compiled.inputs.members, compiled.config)
    legacy_rows = linear_rows(cands, compiled.inputs.members, compiled.config)  # coefficients=None -> legacy path
    legacy_loads = np.array(
        [[row["coefficients"].get(c.candidate_hash, 0.0) for c in cands] for row in legacy_rows],
        dtype=float,
    )
    assert fast_loads.shape == legacy_loads.shape
    np.testing.assert_allclose(fast_loads, legacy_loads, rtol=1e-10, atol=1e-10)


def test_vectorized_preserves_missing_field_error_and_lazy_if():
    """Accessing missing pv_lot_kg raises on active branch, but NOT on an untaken if-branch."""
    members = (
        CandidateMember("F1", "P", "S", frozenset({"L1"}), 500.0, 20.0, 1.0, fixed_pv="PV1", fixed_lot_litres=100.0),
    )
    versions = (ProductionVersion("P", "S", "PV1", 100.0, nominal_lot_kg=None),)
    inputs = CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)

    # 1. Active access to missing pv_lot_kg must raise ValueError.
    bad = SolveRequest.model_validate({
        "config": {"coverage_mode": "PARETO", "matrix_mode": "OFF", "pv_mode": "OPTIMIZED"},
        "constraints": [{
            "kind": "selection_bound",
            "constraint_id": "needs-kg",
            "approval_status": "approved",
            "measure": {"op": "field", "field": "group.pv_lot_kg"},
            "upper": 500.0,
        }],
    })
    compiled_bad = compile_request(bad, inputs)
    pools_bad = generate_candidate_pools(compiled_bad.inputs.members, compiled_bad.inputs.production_versions, compiled_bad.config)
    cands_bad, coeffs_bad = strategy_candidates(_eligible_candidates(pools_bad, compiled_bad.config), compiled_bad.inputs.members, compiled_bad.config)
    with pytest.raises(ValueError, match="pv_lot_kg"):
        block_rule_loads(cands_bad, coeffs_bad, compiled_bad.inputs.members, compiled_bad.config)

    # 2. Untaken if-branch referencing missing pv_lot_kg must NOT raise.
    safe = SolveRequest.model_validate({
        "config": {"coverage_mode": "PARETO", "matrix_mode": "OFF", "pv_mode": "OPTIMIZED"},
        "constraints": [{
            "kind": "selection_bound",
            "constraint_id": "lazy-kg",
            "approval_status": "approved",
            "measure": {
                "op": "if",
                "args": [
                    {"op": "gt", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": 999}]},
                    {"op": "field", "field": "group.pv_lot_kg"},
                    {"op": "literal", "value": 0},
                ],
            },
            "upper": 500.0,
        }],
    })
    compiled_safe = compile_request(safe, inputs)
    pools_safe = generate_candidate_pools(compiled_safe.inputs.members, compiled_safe.inputs.production_versions, compiled_safe.config)
    cands_safe, coeffs_safe = strategy_candidates(_eligible_candidates(pools_safe, compiled_safe.config), compiled_safe.inputs.members, compiled_safe.config)
    loads_safe = block_rule_loads(cands_safe, coeffs_safe, compiled_safe.inputs.members, compiled_safe.config)
    assert np.all(loads_safe == 0.0)


def test_cumulative_per_block_budget_stops_refinement_without_marking_run_time_limited(monkeypatch):
    """When per_block_total_seconds expires mid-block, refinement stops with block_budget_reached."""
    from production_wheel.optimization import block_session
    from production_wheel.pareto import block_deadline_summary

    inputs = _sample_inputs()
    req = SolveRequest.model_validate({
        "config": {"coverage_mode": "PARETO", "matrix_mode": "OFF", "pv_mode": "OPTIMIZED"},
    })
    compiled = compile_request(req, inputs)
    pools = generate_candidate_pools(compiled.inputs.members, compiled.inputs.production_versions, compiled.config)

    # Slow down each solve slightly so a 0.05s per_block_total_seconds budget expires after the 1st anchor.
    real_solve = block_session.BlockSolverSession.solve

    def slow_solve(self, *args, **kwargs):
        time.sleep(0.06)
        return real_solve(self, *args, **kwargs)

    monkeypatch.setattr(block_session.BlockSolverSession, "solve", slow_solve)
    res = build_greenfield_block_options(
        pools,
        compiled.inputs.members,
        compiled.config,
        option_count=5,
        per_block_total_seconds=0.05,
        worker_count=1,
    )
    assert any(a.refinement_reason == "block_budget_reached" for a in res.solve_audits)
    # Run-level deadline was NOT hit, so block_deadline_summary must NOT mark the run time_limited!
    time_limited, details = block_deadline_summary(res)
    assert time_limited is False
    assert details == []
