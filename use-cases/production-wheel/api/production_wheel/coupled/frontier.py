"""Rule-coupled frontier: per-block options coordinated under plant-wide rule rows.

Plant-wide ``selection_bound`` rules (for example lots per day per tank size)
couple the SEFI blocks. Solving all blocks in one model is intractable on large
plants (about 1.6 million candidates: HiGHS finds no bound in 15 minutes). This
path keeps the scalable per-block search and adds the rule rows to the master:

1. Block options: the usual per-block frontier (anchors plus adaptive epsilons,
   process-parallel), with each option's load on every rule row.
2. Column generation, once for the coverage objective and once for ``J_CH``:
   solve the LP master with penalized slack, read the price of each rule row,
   and ask every affected block for the partition minimizing its objective plus
   price x load (``coupled.pricing``). Repeat until no new option improves the
   LP or the round/time limit is reached.
3. Frontier: the coverage anchor (integer master, minimum coverage then
   ``J_CH``), the lowest feasible ``J_CH``, and epsilon points between them, all
   over the generated options and subject to the rule rows.

Points are optimal at most over the generated options, so the best proof label
is ``restricted-library``. When no combination meets the rules, small instances
fall back to the joint master; large ones report a frontier failure.

With a run deadline (``production_wheel.deadline``), the block search stops
earlier than the deadline to leave time for the pricing models, the price loop
may use the time left until the deadline (it usually stops earlier, at
convergence or after ``DEFAULT_COLUMN_ROUNDS`` rounds), and the integer masters
always run (seconds). A loop or search cut by the deadline marks the result
``time_limited``. ``per_block_total_seconds`` stays the per-SEFI budget of the
block search; it sets the price-loop budget only when no deadline is given.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Sequence

import numpy as np

from production_wheel.candidates import CandidateMember, CandidatePool
from production_wheel.deadline import TimeLimitReached, clamp_seconds, remaining
from production_wheel.optimization.solver import SelectedCandidate, SolveResult
from production_wheel.pareto import (
    GreenfieldBlockFailure,
    GreenfieldBlockOption,
    GreenfieldFrontierResult,
    GreenfieldGlobalSolveAudit,
    _block_option,
    _greenfield_point,
    _low_epsilon_budgets,
    _next_top_up_budget,
    _nondominated_points,
    _portfolio_hash,
    block_deadline_summary,
    build_greenfield_block_options,
)
from production_wheel.rule_models import SelectionBound
from production_wheel.schemas import RunConfig

from .master import RuleRow, minimum_j_ch, option_objective, solve_master, solve_master_lp
from .pricing import BlockPricingData, matrix_cap_for, prepare_block, price_blocks

COUPLED_EXECUTION_MODE = "rule_coupled_block_options"
COUPLED_SOLVER_METHOD = "highs_rule_coupled_partition_master"
# Multiples of the LP prices tried in each pricing round (more variety per round).
PRICE_SCALES = (1.0, 2.0)
DEFAULT_COLUMN_ROUNDS = 10
# Under a run deadline the block search stops this share of the remaining time
# early (at least the minimum), so the pricing models can be prepared and the
# price loop can run: with binding plant rules, block options alone (and the
# single-FINI fallback) usually cannot meet the rules. Measured on a 1.6 M
# candidate plant (local machine, about 3x faster than Cloud Foundry): blocks in
# progress ran up to ~3 min past the stop, pricing models took ~2 min and a
# price round ~25 s.
PRICING_RESERVE_SHARE = 0.40
PRICING_RESERVE_MIN_SECONDS = 300.0
# Floor of an integer master's time limit once the deadline has passed.
MASTER_FLOOR_SECONDS = 10.0
# Time kept after the price loop for the integer masters of the frontier
# (31 masters took about 3 s on a 1.6 M candidate plant).
MASTER_RESERVE_SECONDS = 60.0
# Price-loop budget without a run deadline (tests, scripts):
# max(PRICE_LOOP_MIN_SECONDS, PRICE_LOOP_BLOCK_MULTIPLE x per_block_total_seconds).
PRICE_LOOP_MIN_SECONDS = 300.0
PRICE_LOOP_BLOCK_MULTIPLE = 5
PRICE_LOOP_DEFAULT_BLOCK_SECONDS = 60.0


def price_loop_seconds(coupling_seconds: float | None, per_block_total_seconds: float | None,
                       deadline: float | None) -> float:
    """Time budget of the plant-rule price loop (both objectives together).

    Args:
        coupling_seconds: Explicit budget; overrides everything else when set.
        per_block_total_seconds: The per-SEFI budget of the block search; used
            only without a deadline (60 s when unset).
        deadline: Optional run deadline (``time.monotonic()`` value).

    Returns:
        ``coupling_seconds`` when given; otherwise the time left until the
        deadline when one is given (the loop also stops at convergence or at
        its round limit, usually much earlier); otherwise
        ``max(300, 5 x per_block_total_seconds)``. The caller still caps the
        loop at the time left before the deadline.
    """
    if coupling_seconds is not None:
        return coupling_seconds
    if deadline is not None:
        return remaining(deadline)
    return max(PRICE_LOOP_MIN_SECONDS,
               PRICE_LOOP_BLOCK_MULTIPLE * (per_block_total_seconds or PRICE_LOOP_DEFAULT_BLOCK_SECONDS))


def rule_rows(config: RunConfig) -> tuple[RuleRow, ...]:
    """Selection-bound rules as master rows, in ``linear_rows`` order."""
    return tuple(RuleRow(r.constraint_id, r.lower, r.upper)
                 for r in config.business_rules if isinstance(r, SelectionBound))


def _option_from_selection(data: BlockPricingData, selection, source: str) -> GreenfieldBlockOption:
    """Turn a priced partition into a block option with the usual identity and proof label."""
    selected = tuple(SelectedCandidate(data.candidates[i], data.coefficients[i]) for i in selection.indexes)
    result = SolveResult(
        status="optimal" if selection.optimal else "feasible_limit",
        termination_condition=selection.termination,
        has_incumbent=True,
        result_class="pricing",
        selected=selected,
        objective_levels=(),
        primary_objective=None,
        primary_best_bound=None,
        primary_relative_gap=selection.relative_gap,
        incumbent_objective=None,
        best_bound=None,
        relative_gap=selection.relative_gap,
        candidate_count=len(data.candidates),
        pool_completeness=data.pool.completeness,
    )
    return _block_option(data.pool, result, source)


def _restricted(point):
    """Cap a point's proof label at ``restricted-library`` and name the coupled master."""
    scope = "restricted-library" if point.proof_scope == "exact" else point.proof_scope
    solve_result = replace(point.solve_result, result_class=f"greenfield-{scope}",
                           solver_method=COUPLED_SOLVER_METHOD)
    return replace(point, proof_scope=scope, result_class=f"greenfield-{scope}",
                   solver_method=COUPLED_SOLVER_METHOD, solve_result=solve_result)


class _OptionLibrary:
    """Block options with their rule loads, deduplicated by partition."""

    def __init__(self, data: dict, rows: Sequence[RuleRow]):
        """Start empty for the given prepared blocks and rule rows."""
        self.data = data
        self.rows = rows
        self.options: list[GreenfieldBlockOption] = []
        self.load_rows: list[np.ndarray] = []
        self.indexes: list[tuple[int, ...]] = []
        self._seen: set[tuple] = set()

    def add(self, option: GreenfieldBlockOption) -> bool:
        """Add an option (and its loads) unless the same partition is already there."""
        key = (option.block_key, option.partition_hash)
        if key in self._seen:
            return False
        data = self.data[option.block_key]
        indexes = tuple(data.index[item.candidate.candidate_hash] for item in option.selected)
        self._seen.add(key)
        self.options.append(option)
        self.indexes.append(indexes)
        self.load_rows.append(data.selection_loads(indexes))
        return True

    @property
    def loads(self) -> np.ndarray:
        """Array ``(options, rule rows)``."""
        return np.array(self.load_rows, dtype=float).reshape(len(self.options), len(self.rows))

    def block_indexes(self, block_key) -> list[tuple[int, ...]]:
        """Candidate positions of every option of one block."""
        return [ix for o, ix in zip(self.options, self.indexes) if o.block_key == block_key]


def _infeasibility_detail(rows: Sequence[RuleRow], prices) -> str:
    """Summarize which plant rules still carry positive LP slack and by how much."""
    if prices is None or prices.row_slacks is None or prices.row_loads is None:
        return ", ".join(r.rule_id for r in rows)
    parts = []
    for row, slack, load in zip(rows, prices.row_slacks, prices.row_loads):
        if slack <= 1e-6:
            continue
        if row.upper is not None and load > row.upper + 1e-6:
            parts.append(f"{row.rule_id} (minimum achievable load {load:.2f} exceeds upper bound {row.upper:g})")
        elif row.lower is not None and load < row.lower - 1e-6:
            parts.append(f"{row.rule_id} (maximum achievable load {load:.2f} is below lower bound {row.lower:g})")
        else:
            parts.append(f"{row.rule_id} (unmet slack {slack:.2f})")
    return "; ".join(parts) if parts else ", ".join(r.rule_id for r in rows)


def _generate_columns(library, kind, config, *, rounds, deadline, stage_seconds, worker_count, progress,
                      exact_initial_options=True):
    """Column generation for one master objective.

    Each round prices every block that has a load on a row with a non-zero
    price. Prices are ``-dual`` (HiGHS: reduced cost = c - A^T y), scaled by
    ``PRICE_SCALES``. While the LP master still has positive rule slack,
    soft ``DIAGNOSTIC`` matrix-exception caps are relaxed so hard plant rules
    take priority.

    Stops early when:
    - no rule has a non-zero price or no improving option exists with zero slack
      (``converged``);
    - no improving option exists while slack remains positive: ``infeasible_lp``
      when every block was priced to optimality (proving LP infeasibility over
      the candidate pools), else ``stalled_infeasible``;
    - ``deadline`` is reached (``time``).

    Returns:
        ``(rounds run, stop reason, final_prices)``.
    """
    seed = config.solver_limits.random_seed
    last_prices = None
    for round_number in range(1, rounds + 1):
        if time.monotonic() >= deadline:
            return round_number - 1, "time", last_prices
        prices = solve_master_lp(library.options, library.loads, library.rows, kind, random_seed=seed)
        last_prices = prices
        weights = -prices.rule_duals
        active = np.abs(weights) > 1e-9
        if not active.any():
            return round_number - 1, "converged", prices
        objective = option_objective(library.options, kind)
        has_slack = prices.slack > 1e-9
        requests = []
        for block_key, data in library.data.items():
            if not np.any(data.loads[active]):
                continue
            existing = library.block_indexes(block_key)
            priced = [objective[i] + weights @ library.load_rows[i]
                      for i, o in enumerate(library.options) if o.block_key == block_key]
            start = existing[int(np.argmin(priced))] if existing else ()
            # Hard plant rules always outrank soft DIAGNOSTIC compatibility preferences.
            cap = None if has_slack else matrix_cap_for(data, existing, config)
            requests.append((block_key, kind, [weights * scale for scale in PRICE_SCALES],
                             cap, start))
        done = 0

        def completed():
            """Report pricing progress per block."""
            nonlocal done
            done += 1
            if progress:
                progress(f"pricing_{kind}_round_{round_number}", done, len(requests))

        remaining = max(deadline - time.monotonic(), 1.0)
        results = price_blocks(library.data, requests, time_limit_seconds=min(stage_seconds, remaining),
                               config=config, worker_count=worker_count, on_complete=completed)
        improving = False
        added = False
        all_optimal = exact_initial_options and len(results) == len(requests)
        for block_key, selections in sorted(results.items()):
            data = library.data[block_key]
            if not selections or not selections[0].optimal:
                all_optimal = False
            for selection in selections:
                option = _option_from_selection(data, selection, f"priced_{kind}_{round_number:02d}")
                if not library.add(option):
                    continue
                added = True
                base = option.coverage_numerator if kind == "coverage" else option.j_ch
                reduced = base + weights @ library.load_rows[-1] - prices.block_duals[block_key]
                if reduced < -1e-6 * max(1.0, abs(prices.block_duals[block_key])):
                    improving = True
        if not improving:
            if not has_slack:
                return round_number, "converged", prices
            if not added or all_optimal:
                return round_number, ("infeasible_lp" if all_optimal else "stalled_infeasible"), prices
    return rounds, "round_limit", last_prices


def build_coupled_frontier(
    pools: Sequence[CandidatePool],
    members: Sequence[CandidateMember],
    config: RunConfig,
    *,
    point_count: int = 30,
    block_option_count: int = 5,
    per_block_stage_seconds: float | None = None,
    per_block_total_seconds: float | None = None,
    block_worker_count: int = 2,
    large_block_candidate_threshold: int = 250_000,
    global_epsilon_exponent: float = 2.0,
    progress=None,
    minimum_point_count: int = 30,
    column_rounds: int = DEFAULT_COLUMN_ROUNDS,
    coupling_seconds: float | None = None,
    deadline: float | None = None,
) -> GreenfieldFrontierResult:
    """Build a frontier whose points satisfy plant-wide rules, via block options.

    Args:
        pools, members, config: As ``build_greenfield_frontier``.
        point_count, block_option_count, per_block_stage_seconds,
        per_block_total_seconds, block_worker_count,
        large_block_candidate_threshold, global_epsilon_exponent, progress,
        minimum_point_count: As ``build_greenfield_frontier``.
        column_rounds: Maximum pricing rounds per master objective.
        coupling_seconds: Explicit time for column generation (both
            objectives). Default (None): the time left until ``deadline``
            when one is given, else ``max(300, 5 x per_block_total_seconds)``
            (see ``price_loop_seconds``).
        deadline: Optional run deadline (``time.monotonic()`` value). The block
            search ends ``max(300 s, 40 %)`` of the remaining time before it;
            column generation gets at most the time left before it.

    Raises:
        TimeLimitReached: The deadline cut the search and no combination of
            the options meets the plant rules (nothing to publish).

    Returns:
        ``GreenfieldFrontierResult`` with ``block_execution_mode``
        ``rule_coupled_block_options``. Without a feasible combination, small
        instances (fewer candidates than ``large_block_candidate_threshold``)
        use the joint master and large ones return no points with one
        frontier failure explaining why.
    """
    started = time.monotonic()
    population = tuple(members)
    rows = rule_rows(config)
    block_deadline = (None if deadline is None else
                      deadline - max(PRICING_RESERVE_MIN_SECONDS, PRICING_RESERVE_SHARE * remaining(deadline)))
    block_result = build_greenfield_block_options(
        pools, population, config, option_count=block_option_count,
        per_block_stage_seconds=per_block_stage_seconds, per_block_total_seconds=per_block_total_seconds,
        worker_count=block_worker_count, large_block_candidate_threshold=large_block_candidate_threshold,
        progress=progress, deadline=block_deadline)
    time_limited, time_limit_details = block_deadline_summary(block_result)

    def result(points, options, coverage_hash="", operations_hash="", audits=(), failures=()):
        """Assemble the frontier result with this path's execution mode."""
        target = min(minimum_point_count, point_count)
        return GreenfieldFrontierResult(
            config=config, pools=tuple(pools), members=population, block_options=tuple(options),
            points=tuple(points), coverage_anchor_hash=coverage_hash, operations_anchor_hash=operations_hash,
            elapsed_seconds=time.monotonic() - started, per_block_stage_seconds=per_block_stage_seconds,
            per_block_total_seconds=per_block_total_seconds, block_solve_audits=block_result.solve_audits,
            block_session_audits=block_result.session_audits,
            block_failures=tuple(block_result.failures) + tuple(failures),
            block_execution_mode=COUPLED_EXECUTION_MODE, block_worker_count=block_result.worker_count,
            large_block_candidate_threshold=large_block_candidate_threshold,
            global_epsilon_exponent=global_epsilon_exponent, global_solve_audits=tuple(audits),
            minimum_point_count=target, frontier_shortfall=len(points) < target,
            time_limited=time_limited, time_limit_detail=" ".join(time_limit_details))

    flat_options = [o for block in sorted(block_result.options_by_block) for o in block_result.options_by_block[block]]
    if block_result.failures:
        return result((), flat_options)

    # Pricing data of every block, prepared once in this process (forked to workers).
    by_block = {pool.block_key: tuple(m for m in population if m.block_key == pool.block_key) for pool in pools}
    data = {}
    for number, pool in enumerate(sorted(pools, key=lambda p: p.block_key), start=1):
        data[pool.block_key] = prepare_block(pool, by_block[pool.block_key], config)
        if progress:
            progress("pricing_models", number, len(pools))
    library = _OptionLibrary(data, rows)
    for option in flat_options:
        library.add(option)

    stage_seconds = (per_block_stage_seconds if per_block_stage_seconds is not None
                     else per_block_total_seconds / (2 * block_option_count) if per_block_total_seconds is not None
                     else config.solver_limits.time_limit_seconds)
    budget = price_loop_seconds(coupling_seconds, per_block_total_seconds, deadline)
    # The price loop ends at its own budget or MASTER_RESERVE_SECONDS before the
    # run deadline, whichever is first; it also stops at convergence or after
    # column_rounds rounds.
    before_deadline = max(remaining(deadline) - MASTER_RESERVE_SECONDS, 0.0)
    # The run deadline (not the loop's own budget) is what limits the loop.
    deadline_bound = deadline is not None and before_deadline <= budget
    loop_deadline = time.monotonic() + min(budget, before_deadline)
    infeasible_lp = False
    last_infeasible_prices = None
    for kind in ("coverage", "j_ch"):
        _, reason, final_prices = _generate_columns(
            library, kind, config, rounds=column_rounds, deadline=loop_deadline,
            stage_seconds=stage_seconds, worker_count=block_worker_count,
            progress=progress, exact_initial_options=not time_limited)
        if reason == "time" and deadline_bound:
            time_limited = True
            time_limit_details.append(f"The plant-rule price loop for {kind.replace('_', ' ')} "
                                      "stopped at the time limit.")
        elif reason in ("infeasible_lp", "stalled_infeasible"):
            last_infeasible_prices = final_prices
            if reason == "infeasible_lp":
                infeasible_lp = True
                break

    limits = config.solver_limits
    master_settings = dict(time_limit_seconds=clamp_seconds(limits.time_limit_seconds, deadline,
                                                            MASTER_FLOOR_SECONDS),
                           mip_gap=limits.mip_gap, random_seed=limits.random_seed)
    options, loads = list(library.options), library.loads
    coverage_master = solve_master(options, loads, rows, epsilon_j_ch=None, **master_settings)
    low = minimum_j_ch(options, loads, rows, **master_settings) if coverage_master.selected_options else None
    if not coverage_master.selected_options or low is None:
        if time_limited:
            # The rules may well be satisfiable: the search was cut before the
            # price loop produced options that meet them.
            raise TimeLimitReached(
                "The run time limit was reached before a combination meeting the plant rules "
                f"({', '.join(r.rule_id for r in rows)}) was found. {' '.join(time_limit_details)} "
                "Increase wall_time_seconds.")
        total = sum(len(p.candidates) for p in pools)
        if infeasible_lp:
            detail = _infeasibility_detail(rows, last_infeasible_prices)
            failure = GreenfieldBlockFailure(
                ("*", "*"), total, "infeasible_plant_rules",
                f"Plant rules cannot be satisfied with the available production versions and grouping rules: {detail}.")
            return result((), options, failures=(failure,))
        if total < large_block_candidate_threshold:
            from production_wheel.joint_frontier import build_joint_frontier
            return build_joint_frontier(pools, population, config, point_count=point_count,
                total_seconds=per_block_total_seconds, stage_seconds=per_block_stage_seconds,
                exponent=global_epsilon_exponent, progress=progress, minimum_point_count=minimum_point_count,
                deadline=deadline)
        detail = _infeasibility_detail(rows, last_infeasible_prices)
        failure = GreenfieldBlockFailure(("*", "*"), total, "no_rule_feasible_combination",
            f"No combination of {len(options)} block options satisfies the plant rules "
            f"({detail}) after column generation.")
        return result((), options, failures=(failure,))

    high = max(low, float(coverage_master.j_ch))
    raw_points, audits = [], []
    operations_master = solve_master(options, loads, rows, epsilon_j_ch=low, **master_settings)

    def axes(master):
        """Coverage numerator and J_CH of a master selection."""
        return (float(master.coverage_numerator), float(master.j_ch)) if master.selected_options else None

    anchor_axes = {"coverage": axes(coverage_master), "operations": axes(operations_master)}

    def matches(master, anchor):
        """Whether a point has the same KPI axes as one anchor (as the block path marks)."""
        target = anchor_axes[anchor]
        return target is not None and all(math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-7)
                                          for left, right in zip(axes(master), target))

    def solve_at(index, epsilon, position, kind="schedule"):
        """Solve the coupled master at one epsilon and record the point and its audit."""
        master = solve_master(options, loads, rows, epsilon_j_ch=epsilon, **master_settings)
        if not master.selected_options:
            return
        point = replace(_restricted(_greenfield_point(index, epsilon, master, pools)),
                        coverage_anchor_match=matches(master, "coverage"),
                        operations_anchor_match=matches(master, "operations"))
        raw_points.append(point)
        audits.append(GreenfieldGlobalSolveAudit(
            request_index=index, normalized_position=position, schedule_exponent=global_epsilon_exponent,
            requested_epsilon_j_ch=epsilon, actual_j_ch=float(master.j_ch),
            demand_weighted_mean_coverage_days=float(point.demand_weighted_mean_coverage_days),
            portfolio_hash=str(point.portfolio_hash), status=point.status,
            termination_condition=point.termination_condition, primary_relative_gap=master.primary_gap,
            final_relative_gap=master.final_gap, proof_scope=point.proof_scope, request_kind=kind))
        if progress:
            progress("pareto", index, max(len(budgets), index))

    if high - low <= 1e-7 * max(1.0, abs(high)):
        # Both anchors coincide: one tradeoff, no epsilon interval to sample.
        point = replace(_restricted(_greenfield_point(1, None, coverage_master, pools)),
                        coverage_anchor_match=True, operations_anchor_match=True)
        return result((point,), options, point.portfolio_hash, point.portfolio_hash)
    budgets = _low_epsilon_budgets(low, high, point_count, global_epsilon_exponent)
    for index, epsilon in enumerate(budgets, start=1):
        solve_at(index, epsilon, (index - 1) / max(1, len(budgets) - 1))
    points = _nondominated_points(raw_points)
    target = min(minimum_point_count, point_count)
    cleared, extra = [], 0
    while len(points) < target and extra < 2 * target:
        step = _next_top_up_budget([float(p.j_ch) for p in points], low, high, global_epsilon_exponent, cleared)
        if step is None:
            break
        position, epsilon = step
        extra += 1
        before = len(points)
        solve_at(len(raw_points) + 1, epsilon, position, "top_up")
        points = _nondominated_points(raw_points)
        if len(points) <= before:
            cleared.append(position)
    retained = {p.portfolio_hash for p in points}
    marked, seen = [], set()
    for audit in audits:
        keep = audit.portfolio_hash in retained and audit.portfolio_hash not in seen
        if keep:
            seen.add(audit.portfolio_hash)
        marked.append(replace(audit, retained_nondominated=keep))
    coverage_hash = _portfolio_hash(coverage_master.selected_options)
    operations = min(points, key=lambda p: (p.j_ch, p.demand_weighted_mean_coverage_days), default=None)
    operations_hash = operations.portfolio_hash if operations else ""
    return result(points, options, coverage_hash, operations_hash, marked)
