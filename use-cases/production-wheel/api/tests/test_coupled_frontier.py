"""Rule-coupled frontier: block options coordinated under plant-wide rule rows.

Covers the pricing model (weights move partitions to the larger tank), the
master (duals follow HiGHS's reduced-cost sign, the integer master respects the
rule rows) and the whole path: column generation finds tank-feasible options
that the plain block search does not produce, and a large instance without any
feasible combination reports a frontier failure instead of falling back.
"""

from pathlib import Path

import numpy as np

from production_wheel.business_rules import facts, runner_ratios
from production_wheel.candidates import ProductionVersion
from production_wheel.candidates.generation import generate_candidate_pools
from production_wheel.constraints import compile_request
from production_wheel.coupled.frontier import COUPLED_EXECUTION_MODE, build_coupled_frontier, rule_rows
from production_wheel.coupled.master import solve_master, solve_master_lp
from production_wheel.coupled.pricing import prepare_block, price_block
from production_wheel.pareto import build_greenfield_block_options
from production_wheel.scenarios import CanonicalInputs
from production_wheel.schemas import SolveRequest
from test_business_rules import fixture_inputs, tank_capacity_rule

BLOCKS = ("S", "T")


def two_tank_inputs():
    """Two blocks, each with a small-tank PV (100 L) and a large-tank PV (400 L)."""
    members = fixture_inputs(BLOCKS).members
    versions = tuple(ProductionVersion("P", block, pv, lot)
                     for block in BLOCKS for pv, lot in (("PV1", 100), ("PV2", 400)))
    return CanonicalInputs(Path("."), (), members, versions)


def coupled_case(rules):
    """Compile rules on the two-block tank instance and generate its pools."""
    inputs = two_tank_inputs()
    request = SolveRequest.model_validate({"config": {"coverage_mode": "PARETO", "matrix_mode": "OFF",
                                                      "pv_mode": "OPTIMIZED"}, "constraints": rules})
    compiled = compile_request(request, inputs)
    members = compiled.inputs.members_for(compiled.config)
    pools = compiled.filter_pools(generate_candidate_pools(members, compiled.inputs.production_versions,
                                                           compiled.config))
    return pools, members, compiled.config


def small_tank_load(selected, members, config):
    """Lots per day on the 100 L tank over selected groups (the rule's measure)."""
    ratios = runner_ratios(members, config)
    total = 0.0
    for item in selected:
        candidate = item.candidate
        if candidate.nominal_lot_litres <= 100:
            group = [m for m in members if m.block_key == candidate.block_key and m.fini_id in candidate.member_ids]
            total += facts(candidate, group, config, ratios)["group"]["batches_per_day"]
    return total


def free_small_tank_load():
    """Small-tank load of every point of the unconstrained frontier on this instance."""
    pools, members, config = coupled_case([])
    from production_wheel.pareto import build_greenfield_frontier
    free = build_greenfield_frontier(pools, members, config, point_count=3, block_option_count=3,
                                     per_block_total_seconds=10, block_worker_count=1)
    return [small_tank_load(p.selected, members, config) for p in free.points]


def test_pricing_weight_moves_a_block_to_the_large_tank():
    """With no weight the block picks the small tank; a high small-tank price picks the large one."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1.0)])
    pool = next(p for p in pools if p.block_key == ("P", "S"))
    data = prepare_block(pool, [m for m in members if m.block_key == pool.block_key], config)
    assert data.loads.shape == (1, len(data.candidates))
    free, priced = price_block(data, "coverage", [[0.0], [1e9]], matrix_cap=None, time_limit_seconds=10,
                               mip_gap=0.0, random_seed=0)
    assert data.selection_loads(free.indexes)[0] > 0
    assert data.selection_loads(priced.indexes)[0] == 0
    assert all(data.candidates[i].nominal_lot_litres == 400 for i in priced.indexes)


def test_master_duals_price_the_binding_rule_and_integer_master_respects_it():
    """The LP master prices a binding tank row; the integer master keeps it within bounds."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1.0)])
    rows = rule_rows(config)
    options = build_greenfield_block_options(pools, members, config, option_count=3,
                                             per_block_total_seconds=10, worker_count=1).options_by_block
    flat = [o for key in sorted(options) for o in options[key]]
    data = {key: prepare_block(next(p for p in pools if p.block_key == key),
                               [m for m in members if m.block_key == key], config) for key in options}
    loads = np.array([data[o.block_key].selection_loads(
        [data[o.block_key].index[s.candidate.candidate_hash] for s in o.selected]) for o in flat])
    # Sum of each block's smallest load: feasible by construction and binding.
    cap = sum(min(loads[i, 0] for i, o in enumerate(flat) if o.block_key == key) for key in options)
    tight = [type(rows[0])(rows[0].rule_id, None, float(cap))]
    prices = solve_master_lp(flat, loads, tight, "coverage")
    assert prices.rule_duals.shape == (1,) and prices.slack <= 1e-9
    master = solve_master(flat, loads, tight, epsilon_j_ch=None, time_limit_seconds=10, mip_gap=0.0, random_seed=0)
    assert master.selected_options
    chosen = [flat.index(o) for o in master.selected_options]
    assert loads[chosen, 0].sum() <= cap + 1e-7
    assert sorted(o.block_key for o in master.selected_options) == sorted(options)


def test_column_generation_finds_tank_feasible_options_the_block_search_misses():
    """A cap below every block-search portfolio is met through priced options, without the joint master."""
    loads = free_small_tank_load()
    assert loads and min(loads) > 0
    cap = min(loads) / 4
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, cap)])
    result = build_coupled_frontier(pools, members, config, point_count=3, block_option_count=3,
                                    per_block_total_seconds=10, block_worker_count=1,
                                    large_block_candidate_threshold=1)
    assert result.block_execution_mode == COUPLED_EXECUTION_MODE
    assert result.points and not result.block_failures
    assert any(o.source.startswith("priced_") for o in result.block_options)
    for point in result.points:
        assert small_tank_load(point.selected, members, config) <= cap + 1e-9
        assert point.proof_scope in {"restricted-library", "runtime-limited"}
        assert len({s.candidate.block_key for s in point.selected}) == len(BLOCKS)


def test_large_instance_without_feasible_combination_reports_failure():
    """No PV can meet a zero cap on every tank: column generation stops early with rule diagnostics."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 1000, 0.0, "all-tanks")])
    stages = []
    result = build_coupled_frontier(pools, members, config, point_count=3, block_option_count=3,
                                    per_block_total_seconds=10, block_worker_count=1,
                                    large_block_candidate_threshold=1, column_rounds=10,
                                    progress=lambda stage, cur, tot: stages.append(stage))
    assert not result.points
    assert result.block_failures[-1].error_type == "infeasible_plant_rules"
    assert "all-tanks" in result.block_failures[-1].error_message
    assert "exceeds upper bound" in result.block_failures[-1].error_message
    # Early stop: never runs j_ch pricing rounds or all 10 coverage rounds once LP infeasibility is proven.
    assert not any(stage.startswith("pricing_j_ch_") for stage in stages)
    assert not any(stage == "pricing_coverage_round_10" for stage in stages)


def test_diagnostic_mode_relaxes_matrix_cap_when_hard_rule_requires_avoid_pair():
    """Hard plant rules outrank soft DIAGNOSTIC compatibility preference during pricing."""
    from production_wheel.candidates import CandidateMember
    from production_wheel.schemas import MatrixMode

    # Two FINIs in one block with AVOID volume pair (1.0 vs 5.0), demand_days=10, lot=500 (eff 450):
    # Singletons: R1=45 (1/45=0.0222), R2=9 (1/9=0.1111) -> sum = 0.13333 lots/day.
    # Paired (demand=600): base = 10*450/600 = 7.5 -> R=8 -> 1/8 = 0.125 lots/day <= 0.128.
    members = (
        CandidateMember("F1", "P", "S", frozenset({"L1"}), 100.0, 50.0, 1.0, fixed_pv="PV1", fixed_lot_litres=500.0),
        CandidateMember("F2", "P", "S", frozenset({"L1"}), 500.0, 50.0, 5.0, fixed_pv="PV1", fixed_lot_litres=500.0),
    )
    versions = (ProductionVersion("P", "S", "PV1", 500.0),)
    inputs = CanonicalInputs(Path("."), (), members, versions)
    matrix_pairs = [
        {"volume_a": "1", "volume_b": "1", "status": "Y"},
        {"volume_a": "5", "volume_b": "5", "status": "Y"},
        {"volume_a": "1", "volume_b": "5", "status": "AVOID"},
    ]
    rule = tank_capacity_rule(0, 600, 0.128, "tight-tank")
    request = SolveRequest.model_validate({
        "config": {
            "coverage_mode": "PARETO",
            "matrix_mode": MatrixMode.DIAGNOSTIC.value,
            "matrix_pairs": matrix_pairs,
            "pv_mode": "OPTIMIZED",
            "demand_days": 10,
            "productive_weeks": 2,
        },
        "constraints": [rule],
    })
    compiled = compile_request(request, inputs)
    modeled = compiled.inputs.members_for(compiled.config)
    pools = compiled.filter_pools(generate_candidate_pools(modeled, compiled.inputs.production_versions, compiled.config))
    result = build_coupled_frontier(pools, modeled, compiled.config, point_count=3, block_option_count=3,
                                    per_block_total_seconds=10, block_worker_count=1,
                                    large_block_candidate_threshold=1)
    assert result.points and not result.block_failures
    # Only the paired group (1 group with 2 members, using the AVOID pair) satisfies <= 0.128 lots/day.
    assert len(result.points[0].selected) == 1
    assert len(result.points[0].selected[0].candidate.member_ids) == 2


def test_parallel_and_sequential_pricing_agree():
    """Forked pricing workers return the same frontier axes as in-process pricing."""
    cap = min(free_small_tank_load()) / 4
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, cap)])

    def axes(workers):
        """Frontier KPI axes with the given number of pricing workers."""
        result = build_coupled_frontier(pools, members, config, point_count=3, block_option_count=3,
                                        per_block_total_seconds=10, block_worker_count=workers,
                                        large_block_candidate_threshold=1)
        return sorted((round(p.demand_weighted_mean_coverage_days, 6), round(p.j_ch, 6)) for p in result.points)

    assert axes(1) == axes(2)


def test_phase1_feasibility_overcomes_large_coverage_to_load_slope():
    """Phase-I pure feasibility (base_cost=0) moves high-coverage-slope blocks out of an overloaded tank."""
    from production_wheel.candidates import CandidateMember

    # One block with tiny small-tank load (0.01 lots/day) but huge coverage increase when moving
    # from PV1 (500 L) to PV2 (15000 L), so delta_coverage / delta_load >> initial slack_penalty.
    members = (
        CandidateMember("F1", "P", "S1", frozenset({"L1"}), 5_000.0, 50.0, 1.0, fixed_pv="PV1", fixed_lot_litres=500.0),
    )
    versions = (
        ProductionVersion("P", "S1", "PV1", 500.0),
        ProductionVersion("P", "S1", "PV2", 15000.0),
    )
    inputs = CanonicalInputs(Path("."), (), members, versions)
    rule = tank_capacity_rule(0, 1000, 0.0, "zero-small-tank")
    request = SolveRequest.model_validate({
        "config": {
            "coverage_mode": "PARETO",
            "matrix_mode": "OFF",
            "pv_mode": "OPTIMIZED",
            "demand_days": 1000,
            "productive_weeks": 200,
        },
        "constraints": [rule],
    })
    compiled = compile_request(request, inputs)
    modeled = compiled.inputs.members_for(compiled.config)
    pools = compiled.filter_pools(generate_candidate_pools(modeled, compiled.inputs.production_versions, compiled.config))
    result = build_coupled_frontier(
        pools, modeled, compiled.config, point_count=2, block_option_count=2,
        per_block_total_seconds=10, block_worker_count=1, large_block_candidate_threshold=1,
    )
    assert result.points and not result.block_failures
    assert all(sel.candidate.pv_id == "PV2" for sel in result.points[0].selected)
