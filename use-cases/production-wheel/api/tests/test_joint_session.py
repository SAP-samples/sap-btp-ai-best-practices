"""The persistent joint session must return what the rebuilt joint master returns.

``JointSolverSession`` replaces ``solve_candidate_pools`` in the joint frontier
(plant-wide rules, preferred line). These tests solve the same small instances
both ways and compare statuses, objective tiers and selected KPI axes, and check
that rows and locks of one solve never leak into the next.
"""

import pytest

from production_wheel.business_rules import evaluate, facts, in_scope, linear_rows, number, runner_ratios
from production_wheel.candidates.generation import generate_candidate_pools
from production_wheel.constraints import compile_request
from production_wheel.optimization import JointSolverSession, solve_candidate_pools
from production_wheel.rule_models import SelectionBound
from production_wheel.schemas import CoverageMode, SolveRequest
from test_business_rules import expression, fixture_inputs, tank_capacity_rule, tank_inputs


def plant_total(lower, upper, rule_id="groups"):
    """Number of selected groups across the plant stays within [lower, upper]."""
    return {"kind": "selection_bound", "constraint_id": rule_id, "approval_status": "approved",
            "scope": {"plant": "P"}, "measure": expression("literal", value=1),
            "lower": lower, "upper": upper}


def joint_case(rules, inputs, **settings):
    """Compile a request and generate its pools exactly as the frontier does.

    Returns:
        ``(pools, members, config)`` ready for both solvers.
    """
    request = SolveRequest.model_validate({"config": {"coverage_mode": "PARETO", "matrix_mode": "OFF",
                                                      **settings}, "constraints": rules})
    compiled = compile_request(request, inputs)
    members = compiled.inputs.members_for(compiled.config)
    pools = compiled.filter_pools(generate_candidate_pools(members, compiled.inputs.production_versions,
                                                           compiled.config))
    return pools, members, compiled.config


def axes(result):
    """Coverage numerator and J_CH of a solve's selection, rounded for comparison."""
    coverage = sum(s.coefficients.coverage_days * s.coefficients.group_demand_litres for s in result.selected)
    return round(coverage, 6), round(sum(s.coefficients.j_ch for s in result.selected), 6)


def tiers(result):
    """Objective tiers without the rank diagnostic (ties may pick another equal portfolio)."""
    return [(level.name, round(level.value, 6), level.termination_condition)
            for level in result.objective_levels if level.name != "stable_candidate_rank_diagnostic"]


def assert_same(reference, persistent):
    """Both solvers agree on outcome, tiers and the KPI axes of the selection."""
    assert persistent.status == reference.status
    assert persistent.has_incumbent == reference.has_incumbent
    assert persistent.result_class == reference.result_class
    assert tiers(persistent) == tiers(reference)
    if reference.has_incumbent:
        assert axes(persistent) == axes(reference)


CASES = {
    "plant total across two blocks": lambda: joint_case([plant_total(3, 3)], fixture_inputs(("S", "T"))),
    "tank capacity, optimized PV": lambda: joint_case([tank_capacity_rule(0, 100, 0.01)], tank_inputs(),
                                                     pv_mode="OPTIMIZED"),
    "preferred line with a plant total": lambda: joint_case([plant_total(1, 3)], fixture_inputs(("S", "T")),
                                                           preferred_line="6"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_persistent_session_matches_rebuilt_master(name):
    """Anchors and epsilon points agree with solve_candidate_pools on one reused model."""
    pools, members, config = CASES[name]()
    session = JointSolverSession(pools, members, config)

    def reference(mode, epsilon=None, preferred=None):
        """Solve with the rebuilt master under the same mode."""
        return solve_candidate_pools(pools, members, config.model_copy(update={"coverage_mode": mode}),
                                     j_ch_epsilon=epsilon, preferred_line_minimum=preferred)

    coverage = reference(CoverageMode.GREENFIELD_COVERAGE)
    assert_same(coverage, session.solve(CoverageMode.GREENFIELD_COVERAGE))
    preferred = None
    if config.preferred_line:
        preferred = sum(s.candidate.group_demand_litres for s in coverage.selected
                        if s.candidate.selected_line == config.preferred_line)
    operations = reference(CoverageMode.GREENFIELD_OPERATIONS, preferred=preferred)
    assert_same(operations, session.solve(CoverageMode.GREENFIELD_OPERATIONS, preferred_line_minimum=preferred))
    low, high = axes(operations)[1], axes(coverage)[1]
    for epsilon in sorted({low, (low + high) / 2, high}):
        assert_same(reference(CoverageMode.PARETO, epsilon, preferred),
                    session.solve(CoverageMode.PARETO, j_ch_epsilon=epsilon, preferred_line_minimum=preferred))
    # Back to an anchor: the epsilon and preferred rows and every lock are gone.
    assert_same(coverage, session.solve(CoverageMode.GREENFIELD_COVERAGE))
    assert not list(session.model.lexicographic_locks.values())
    metrics = session.metrics
    assert metrics.model_build_count == 1 and metrics.solver_call_count >= 6


def test_plant_rules_hold_and_previous_incumbent_is_used_only_when_valid():
    """Every solve respects the plant total; a start breaking the epsilon falls back to singletons."""
    pools, members, config = CASES["plant total across two blocks"]()
    session = JointSolverSession(pools, members, config)
    coverage = session.solve(CoverageMode.GREENFIELD_COVERAGE)
    operations = session.solve(CoverageMode.GREENFIELD_OPERATIONS,
                               warm_start_candidate_hashes=[s.candidate.candidate_hash for s in coverage.selected])
    assert len(coverage.selected) == 3 and len(operations.selected) == 3
    assert operations.warm_start_kind == "previous_incumbent"
    low, high = axes(operations)[1], axes(coverage)[1]
    if high > low:
        point = session.solve(CoverageMode.PARETO, j_ch_epsilon=low,
                              warm_start_candidate_hashes=[s.candidate.candidate_hash for s in coverage.selected])
        assert point.warm_start_kind == "singleton"
    with pytest.raises(ValueError, match="PARETO"):
        session.solve(CoverageMode.PARETO)


def test_rule_without_candidates_in_scope_reports_infeasible_without_solving():
    """A bound that excludes zero on an empty scope is infeasible for every solve.

    The request compiler refuses such rules, so the config is changed after compiling.
    """
    pools, members, config = joint_case([plant_total(1, None)], fixture_inputs(("S", "T")))
    rule = config.business_rules[0]
    config = config.model_copy(update={"business_rules": (
        rule.model_copy(update={"scope": rule.scope.model_copy(update={"sefi": "MISSING"})}),)})
    # Pools carry the structural fingerprint, which includes the rules.
    pools = generate_candidate_pools(members, fixture_inputs(("S", "T")).production_versions, config)
    session = JointSolverSession(pools, members, config)
    result = session.solve(CoverageMode.GREENFIELD_COVERAGE)
    assert result.status == "infeasible" and not result.has_incumbent and session.model is None
    reference = solve_candidate_pools(pools, members,
                                      config.model_copy(update={"coverage_mode": CoverageMode.GREENFIELD_COVERAGE}))
    assert reference.status == "infeasible"


def test_linear_rows_build_facts_once_but_keep_per_rule_values():
    """Rows equal a per-rule evaluation, including rules with different scopes."""
    rules = [tank_capacity_rule(0, 100, 0.01), {**plant_total(1, 4, "only-t"), "scope": {"plant": "P", "sefi": "T"}},
             plant_total(0, 9, "all")]
    pools, members, config = joint_case(rules, fixture_inputs(("S", "T")))
    candidates = [c for pool in pools for c in pool.candidates]
    by_key = {(*m.block_key, m.fini_id): m for m in members}
    ratios = runner_ratios(members, config)
    expected = []
    for rule in (r for r in config.business_rules if isinstance(r, SelectionBound)):
        coefficients = {}
        for c in candidates:
            if in_scope(c.block_key, rule.scope):
                data = facts(c, [by_key[(*c.block_key, f)] for f in c.member_ids], config, ratios)
                coefficients[c.candidate_hash] = number(evaluate(rule.measure, data))
        expected.append({"rule_id": rule.constraint_id, "coefficients": coefficients,
                         "lower": rule.lower, "upper": rule.upper})
    assert linear_rows(candidates, members, config) == expected
    only_t = next(row for row in expected if row["rule_id"] == "only-t")
    assert only_t["coefficients"] and len(only_t["coefficients"]) < len(candidates)
