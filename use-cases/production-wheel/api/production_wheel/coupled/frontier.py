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
block search; it sets the price-loop budget only when no deadline is given
(see ``price_loop_seconds`` and ``docs/run-budget.md``).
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
from production_wheel.rule_models import SelectionBound, UtilizationBalance
from production_wheel.schemas import RunConfig

from .master import (
    BalanceSpec,
    RuleRow,
    minimum_j_ch,
    option_exceeds,
    option_objective,
    solve_master,
    solve_master_lp,
    solve_minimum_exceeds,
    solve_minimum_soft_slack,
)
from .pricing import BlockPricingData, matrix_cap_for, prepare_block, prepare_blocks, price_blocks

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
    """Selection-bound rules as master rows, in ``coupled_measure_specs`` order."""
    return tuple(RuleRow(r.constraint_id, r.lower, r.upper)
                 for r in config.business_rules if isinstance(r, SelectionBound))


def balance_specs(config: RunConfig) -> tuple[BalanceSpec, ...]:
    """Utilization-balance rules referencing bucket columns after ``rule_rows``."""
    offset = sum(1 for r in config.business_rules if isinstance(r, SelectionBound))
    specs: list[BalanceSpec] = []
    for rule in config.business_rules:
        if not isinstance(rule, UtilizationBalance):
            continue
        k = len(rule.buckets)
        specs.append(
            BalanceSpec(
                rule_id=rule.constraint_id,
                enforcement=rule.enforcement,
                bucket_row_indexes=tuple(range(offset, offset + k)),
                capacities=tuple(float(b.capacity) for b in rule.buckets),
                max_spread=rule.max_spread,
                max_utilization=rule.max_utilization,
                elastic_tolerance=float(rule.elastic_tolerance),
            )
        )
        offset += k
    return tuple(specs)


def _row_senses(rows: Sequence[RuleRow], specs: Sequence[BalanceSpec]) -> tuple[str, ...]:
    """Return polish-preservation sense per column of ``loads``."""
    senses: list[str] = []
    for row in rows:
        if row.lower is None and row.upper is not None:
            senses.append("upper")
        elif row.lower is not None and row.upper is None:
            senses.append("lower")
        else:
            senses.append("equal")
    for spec in specs:
        for _ in spec.bucket_row_indexes:
            senses.append("equal")
    return tuple(senses)


def _fast_precheck_from_pools(
    pools: Sequence[CandidatePool],
    population: Sequence[CandidateMember],
    config: RunConfig,
) -> dict | None:
    """Run the <1s aggregate LP precheck using PVs visible in the candidate pools."""
    from pathlib import Path
    from production_wheel.candidates.models import ProductionVersion
    from production_wheel.precheck import precheck_rules
    from production_wheel.scenarios import CanonicalInputs

    seen_pvs: dict[tuple[str, str, str], ProductionVersion] = {}
    for pool in pools:
        plant, sefi = pool.block_key
        for cand in pool.candidates:
            key = (plant, sefi, cand.pv_id)
            if key not in seen_pvs:
                seen_pvs[key] = ProductionVersion(
                    plant=plant,
                    sefi=sefi,
                    pv_id=cand.pv_id,
                    nominal_lot_litres=cand.nominal_lot_litres,
                    active=True,
                    nominal_lot_kg=getattr(cand, "nominal_lot_kg", None),
                )
    if not seen_pvs:
        return None
    inputs = CanonicalInputs(
        extracted_directory=Path("."),
        fini_rows=(),
        members=tuple(population),
        production_versions=tuple(seen_pvs.values()),
        optimized_pv_members=tuple(population),
    )
    return precheck_rules(inputs, config)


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

    def __init__(self, data: dict, rows: Sequence[RuleRow], load_columns: int | None = None):
        """Start empty for the given prepared blocks and rule rows."""
        self.data = data
        self.rows = rows
        self.load_columns = len(rows) if load_columns is None else int(load_columns)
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
        """Array ``(options, load_columns)``."""
        return np.array(self.load_rows, dtype=float).reshape(len(self.options), self.load_columns)

    def block_indexes(self, block_key) -> list[tuple[int, ...]]:
        """Candidate positions of every option of one block."""
        return [ix for o, ix in zip(self.options, self.indexes) if o.block_key == block_key]


def _infeasibility_detail(rows: Sequence[RuleRow], prices, specs: Sequence[BalanceSpec] = ()) -> str:
    """Summarize which plant rules still carry positive LP slack and by how much."""
    if prices is None:
        return ", ".join([*(r.rule_id for r in rows), *(s.rule_id for s in specs)])
    parts = []
    if prices.row_slacks is not None and prices.row_loads is not None:
        for row, slack, load in zip(rows, prices.row_slacks, prices.row_loads):
            if slack <= 1e-6:
                continue
            if row.upper is not None and load > row.upper + 1e-6:
                parts.append(f"{row.rule_id} (minimum achievable load {load:.2f} exceeds upper bound {row.upper:g})")
            elif row.lower is not None and load < row.lower - 1e-6:
                parts.append(f"{row.rule_id} (maximum achievable load {load:.2f} is below lower bound {row.lower:g})")
            else:
                parts.append(f"{row.rule_id} (unmet slack {slack:.2f})")
    for rule_id, spread, peak, b_slack in getattr(prices, "balance_slacks", ()):
        if b_slack > 1e-6:
            parts.append(
                f"{rule_id} (best achievable spread {spread * 100:.1f} pp, peak {peak * 100:.1f}%, unmet slack {b_slack * 100:.1f} pp)"
            )
    return "; ".join(parts) if parts else ", ".join([*(r.rule_id for r in rows), *(s.rule_id for s in specs)])


def _has_integer_master_solution(library, specs, *, deadline, random_seed) -> bool:
    """Fast integer feasibility probe on the current option library."""
    rem = deadline - time.monotonic()
    if rem <= 0.5 or not library.options:
        return False
    probe = solve_master(
        list(library.options),
        library.loads,
        library.rows,
        epsilon_j_ch=None,
        balance_specs=specs,
        time_limit_seconds=min(10.0, rem),
        mip_gap=0.5,
        random_seed=random_seed,
    )
    return bool(probe.selected_options)


def _generate_columns(library, kind, config, *, rounds, deadline, stage_seconds, worker_count, progress,
                      exact_initial_options=True, specs: Sequence[BalanceSpec] = (),
                      exceeds_cap: float | None = None, block_exceeds_caps: dict | None = None):
    """Column generation for one master objective with damped dual stabilization and integer gap check."""
    seed = config.solver_limits.random_seed
    last_prices = None
    prev_weights: np.ndarray | None = None
    has_hard_rules = bool(library.rows) or any(s.enforcement == "hard" for s in specs)
    lp_feasible_seen = False
    for round_number in range(1, rounds + 1):
        if time.monotonic() >= deadline:
            return round_number - 1, "time", last_prices
        prices = solve_master_lp(
            library.options,
            library.loads,
            library.rows,
            kind,
            balance_specs=specs,
            random_seed=seed,
            exceeds_cap=exceeds_cap,
        )
        last_prices = prices
        weights = -prices.rule_duals
        exc_weight = max(0.0, -float(prices.exceeds_dual))
        has_slack = prices.slack > 1e-9
        if not has_slack:
            lp_feasible_seen = True
        active = np.abs(weights) > 1e-9
        if not active.any() and exc_weight <= 1e-9:
            if (
                not has_slack
                and has_hard_rules
                and prices.fractional_blocks
                and not _has_integer_master_solution(library, specs, deadline=deadline, random_seed=seed)
            ):
                # LP is feasible with fractional block choices, but no integer combination exists yet.
                pass
            else:
                return round_number - 1, "converged", prices
        # Damped dual stabilization: when duals oscillate across rounds, add a
        # midpoint weight vector alongside PRICE_SCALES to dampen bang-bang swings.
        weight_sets = [weights * scale for scale in PRICE_SCALES]
        if prev_weights is not None and prev_weights.shape == weights.shape:
            if float(np.dot(prev_weights, weights)) < 0.0 or (round_number >= 3 and prices.slack > 1e-9):
                weight_sets.append(0.5 * (weights + prev_weights))
        prev_weights = weights.copy()

        objective = option_objective(library.options, kind)
        opt_exc = option_exceeds(library.options) if exc_weight > 1e-9 else None
        requests = []
        for block_key, data in library.data.items():
            affected_by_rules = bool(active.any() and np.any(data.loads[active]))
            affected_by_exc = bool(exc_weight > 1e-9 and np.any(data.exceeds_filling_roc))
            is_fractional = block_key in prices.fractional_blocks
            if not affected_by_rules and not affected_by_exc and not is_fractional:
                continue
            existing = library.block_indexes(block_key)
            priced = [
                objective[i]
                + (exc_weight * opt_exc[i] if opt_exc is not None else 0.0)
                + weights @ library.load_rows[i]
                for i, o in enumerate(library.options)
                if o.block_key == block_key
            ]
            start = existing[int(np.argmin(priced))] if existing else ()
            # Hard plant rules always outrank soft DIAGNOSTIC compatibility preferences.
            cap = None if (has_slack or kind in ("exceeds", "feasibility")) else matrix_cap_for(data, existing, config)
            blk_exc_cap = (
                None
                if (has_slack or kind in ("exceeds", "feasibility") or block_exceeds_caps is None)
                else block_exceeds_caps.get(block_key)
            )
            requests.append((block_key, kind, weight_sets, cap, start, blk_exc_cap, exc_weight))
        done = 0

        def completed():
            """Report pricing progress per block."""
            nonlocal done
            done += 1
            if progress:
                progress(f"pricing_{kind}_round_{round_number}", done, len(requests))

        rem = max(deadline - time.monotonic(), 1.0)
        results = price_blocks(library.data, requests, time_limit_seconds=min(stage_seconds, rem),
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
                if kind == "feasibility":
                    base = 0.0
                elif kind == "exceeds":
                    base = sum(float(item.coefficients.exceeds_filling_roc_cap) for item in option.selected)
                elif kind == "coverage":
                    base = option.coverage_numerator
                else:
                    base = option.j_ch
                exc_contrib = (
                    exc_weight * sum(float(item.coefficients.exceeds_filling_roc_cap) for item in option.selected)
                    if kind not in ("exceeds", "feasibility") and exc_weight > 1e-9
                    else 0.0
                )
                reduced = base + exc_contrib + weights @ library.load_rows[-1] - prices.block_duals[block_key]
                if reduced < -1e-6 * max(1.0, abs(prices.block_duals[block_key])):
                    improving = True
        if not improving:
            if not has_slack:
                if (
                    has_hard_rules
                    and prices.fractional_blocks
                    and round_number < rounds
                    and time.monotonic() < deadline
                    and not _has_integer_master_solution(library, specs, deadline=deadline, random_seed=seed)
                ):
                    # Probe fractional blocks with stronger/perturbed dual scales to close the LP-integer gap.
                    scale_bump = 2.0 ** min(round_number, 4)
                    perturbed = [
                        weights * scale_bump,
                        weights * (-scale_bump),
                        weights + np.where(np.abs(weights) > 1e-9, np.sign(weights) * scale_bump, scale_bump),
                    ]
                    frac_reqs = [
                        (bk, kind, perturbed, None, (), None, exc_weight)
                        for bk in prices.fractional_blocks
                        if bk in library.data
                    ]
                    if frac_reqs:
                        rem_frac = max(deadline - time.monotonic(), 1.0)
                        frac_res = price_blocks(
                            library.data, frac_reqs, time_limit_seconds=min(stage_seconds, rem_frac),
                            config=config, worker_count=worker_count,
                        )
                        extra_added = False
                        for bk, selections in sorted(frac_res.items()):
                            data = library.data[bk]
                            for selection in selections:
                                if library.add(_option_from_selection(data, selection, f"intgap_{kind}_{round_number:02d}")):
                                    extra_added = True
                        if extra_added:
                            continue
                    return round_number, "lp_feasible_no_integer", prices
                # Hard rules are satisfied (even if soft balance carries its minimum possible slack).
                return round_number, "converged", prices
            if not added or all_optimal:
                return round_number, ("infeasible_lp" if all_optimal else "stalled_infeasible"), prices
    return rounds, ("lp_feasible_no_integer" if lp_feasible_seen and has_hard_rules else "round_limit"), last_prices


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
    specs = balance_specs(config)
    total_load_cols = len(rows) + sum(len(spec.bucket_row_indexes) for spec in specs)

    # Fast-fail (<1s) aggregate LP pre-check before starting block search or pricing models.
    precheck = _fast_precheck_from_pools(pools, population, config)
    if precheck and precheck.get("blocking"):
        total = sum(len(p.candidates) for p in pools)
        detail_parts = []
        for diag in precheck.get("rule_diagnostics", []):
            if diag.get("status") != "infeasible":
                continue
            cid = diag["constraint_id"]
            if diag.get("kind") == "selection_bound":
                achieved = diag.get("achieved_lp_load", 0.0)
                if diag.get("upper") is not None and achieved > diag["upper"] + 1e-6:
                    detail_parts.append(
                        f"{cid} (minimum achievable load {achieved:.2f} exceeds upper bound {diag['upper']:g})"
                    )
                elif diag.get("lower") is not None and achieved < diag["lower"] - 1e-6:
                    detail_parts.append(
                        f"{cid} (maximum achievable load {achieved:.2f} is below lower bound {diag['lower']:g})"
                    )
                else:
                    detail_parts.append(f"{cid} (unmet slack {diag.get('slack', 0.0):.2f})")
            else:
                detail_parts.append(
                    f"{cid} (spread {diag.get('achieved_spread_pct', 0.0):.1f} pp, "
                    f"peak {diag.get('achieved_peak_pct', 0.0):.1f}%)"
                )
        detail = "; ".join(detail_parts) or "; ".join(precheck.get("errors", []))
        if precheck.get("summary"):
            detail = f"{detail}. {precheck['summary']}"
        target = min(minimum_point_count, point_count)
        failure = GreenfieldBlockFailure(
            ("*", "*"),
            total,
            "infeasible_plant_rules",
            f"Plant rules cannot be satisfied with the available production versions (fast pre-check): {detail}",
        )
        return GreenfieldFrontierResult(
            config=config, pools=tuple(pools), members=population, block_options=(),
            points=(), coverage_anchor_hash="", operations_anchor_hash="",
            elapsed_seconds=time.monotonic() - started, per_block_stage_seconds=per_block_stage_seconds,
            per_block_total_seconds=per_block_total_seconds, block_solve_audits=(),
            block_session_audits=(), block_failures=(failure,),
            block_execution_mode=COUPLED_EXECUTION_MODE, block_worker_count=block_worker_count,
            large_block_candidate_threshold=large_block_candidate_threshold,
            global_epsilon_exponent=global_epsilon_exponent, global_solve_audits=(),
            minimum_point_count=target, frontier_shortfall=True,
            time_limited=False, time_limit_detail="",
        )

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

    # Pricing data of every block, prepared once (vectorized + parallel forked workers).
    by_block = {pool.block_key: tuple(m for m in population if m.block_key == pool.block_key) for pool in pools}
    data = prepare_blocks(pools, by_block, config, worker_count=block_worker_count, progress=progress)
    library = _OptionLibrary(data, rows, load_columns=total_load_cols)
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
    limits = config.solver_limits
    master_settings = dict(time_limit_seconds=clamp_seconds(limits.time_limit_seconds, deadline,
                                                            MASTER_FLOOR_SECONDS),
                           mip_gap=limits.mip_gap, random_seed=limits.random_seed)
    # Phase-I pure feasibility column generation: when initial block options violate any hard
    # plant rule, drive hard slack to 0 with base_cost = 0 so large coverage_numerator scales
    # cannot overwhelm slack_penalty and stall column generation on feasible instances.
    has_hard_rules = bool(rows) or any(s.enforcement == "hard" for s in specs)
    lp_gap_only = False
    if has_hard_rules:
        init_prices = solve_master_lp(
            library.options,
            library.loads,
            library.rows,
            "feasibility",
            balance_specs=specs,
            random_seed=limits.random_seed,
        )
        if init_prices.slack > 1e-9:
            _, reason, final_prices = _generate_columns(
                library, "feasibility", config, rounds=column_rounds, deadline=loop_deadline,
                stage_seconds=stage_seconds, worker_count=block_worker_count,
                progress=progress, exact_initial_options=not time_limited, specs=specs)
            if reason == "time" and deadline_bound:
                time_limited = True
                time_limit_details.append("The Phase-I feasibility price loop stopped at the time limit.")
            elif reason == "lp_feasible_no_integer":
                lp_gap_only = True
                last_infeasible_prices = final_prices
            elif reason in ("infeasible_lp", "stalled_infeasible"):
                last_infeasible_prices = final_prices
                if reason == "infeasible_lp":
                    infeasible_lp = True

    enforce_exceeds = (
        not infeasible_lp
        and config.cycle_stock_policy.enforce_group_filling_roc
        and any(np.any(d.exceeds_filling_roc) for d in data.values())
    )
    pass0_exceeds_cap: float | None = None
    block_exceeds_caps: dict | None = None
    if enforce_exceeds:
        _, reason, final_prices = _generate_columns(
            library, "exceeds", config, rounds=column_rounds, deadline=loop_deadline,
            stage_seconds=stage_seconds, worker_count=block_worker_count,
            progress=progress, exact_initial_options=not time_limited, specs=specs)
        if reason == "time" and deadline_bound:
            time_limited = True
            time_limit_details.append("The plant-rule price loop for filling-RoC cap "
                                      "stopped at the time limit.")
        elif reason in ("infeasible_lp", "stalled_infeasible"):
            last_infeasible_prices = final_prices
            if reason == "infeasible_lp":
                infeasible_lp = True
        if not infeasible_lp:
            pass0_exceeds_cap = solve_minimum_exceeds(
                list(library.options), library.loads, rows, specs, **master_settings
            )
            if pass0_exceeds_cap is not None:
                # When global min exceeds equals the sum of per-block minimums, every block
                # must stay at its own minimum; cap pricing per block so coverage/J_CH rounds
                # stay strictly inside the Tier-0 manifold.
                per_block_min: dict = {}
                for opt in library.options:
                    val = sum(float(item.coefficients.exceeds_filling_roc_cap) for item in opt.selected)
                    prev = per_block_min.get(opt.block_key)
                    if prev is None or val < prev:
                        per_block_min[opt.block_key] = val
                if abs(pass0_exceeds_cap - sum(per_block_min.values())) <= 1e-6:
                    block_exceeds_caps = per_block_min

    if not infeasible_lp:
        for kind in ("coverage", "j_ch"):
            _, reason, final_prices = _generate_columns(
                library, kind, config, rounds=column_rounds, deadline=loop_deadline,
                stage_seconds=stage_seconds, worker_count=block_worker_count,
                progress=progress, exact_initial_options=not time_limited, specs=specs,
                exceeds_cap=pass0_exceeds_cap, block_exceeds_caps=block_exceeds_caps)
            if reason == "time" and deadline_bound:
                time_limited = True
                time_limit_details.append(f"The plant-rule price loop for {kind.replace('_', ' ')} "
                                          "stopped at the time limit.")
            elif reason == "lp_feasible_no_integer":
                lp_gap_only = True
                last_infeasible_prices = final_prices
            elif reason in ("infeasible_lp", "stalled_infeasible"):
                last_infeasible_prices = final_prices
                if reason == "infeasible_lp":
                    infeasible_lp = True
                    break

    options, loads = list(library.options), library.loads
    # Lexicographic Tier 0a for filling-RoC cap: lock global minimum exceeding groups under hard rules.
    exceeds_cap: float | None = None
    if enforce_exceeds:
        exceeds_cap = solve_minimum_exceeds(options, loads, rows, specs, **master_settings)
    # Lexicographic Tier 0b for soft UtilizationBalance rules: find minimum achievable
    # balance slack s*, lock total soft slack <= s* (+ elastic_tolerance if s* > 0).
    soft_specs = [spec for spec in specs if spec.enforcement == "soft"]
    soft_slack_cap: float | None = None
    if soft_specs:
        min_slack = solve_minimum_soft_slack(
            options, loads, rows, specs, exceeds_cap=exceeds_cap, **master_settings
        )
        if min_slack is not None:
            if min_slack <= 1e-6:
                soft_slack_cap = 1e-6
            else:
                headroom = max(spec.elastic_tolerance for spec in soft_specs)
                soft_slack_cap = min_slack + headroom
    master_kwargs = {
        **master_settings,
        "balance_specs": specs,
        "soft_slack_cap": soft_slack_cap,
        "exceeds_cap": exceeds_cap,
    }
    coverage_master = solve_master(options, loads, rows, epsilon_j_ch=None, **master_kwargs)
    low = minimum_j_ch(options, loads, rows, **master_kwargs) if coverage_master.selected_options else None
    if not coverage_master.selected_options or low is None:
        all_rule_ids = [*(r.rule_id for r in rows), *(s.rule_id for s in specs)]
        if time_limited:
            # The rules may well be satisfiable: the search was cut before the
            # price loop produced options that meet them.
            raise TimeLimitReached(
                "The run time limit was reached before a combination meeting the plant rules "
                f"({', '.join(all_rule_ids)}) was found. {' '.join(time_limit_details)} "
                "Increase wall_time_seconds.")
        total = sum(len(p.candidates) for p in pools)
        if infeasible_lp:
            detail = _infeasibility_detail(rows, last_infeasible_prices, specs)
            failure = GreenfieldBlockFailure(
                ("*", "*"), total, "infeasible_plant_rules",
                f"Plant rules cannot be satisfied with the available production versions and grouping rules: {detail}.")
            return result((), options, failures=(failure,))
        if total < large_block_candidate_threshold and not specs:
            from production_wheel.joint_frontier import build_joint_frontier
            return build_joint_frontier(pools, population, config, point_count=point_count,
                total_seconds=per_block_total_seconds, stage_seconds=per_block_stage_seconds,
                exponent=global_epsilon_exponent, progress=progress, minimum_point_count=minimum_point_count,
                deadline=deadline)
        detail = _infeasibility_detail(rows, last_infeasible_prices, specs)
        gap_note = (
            " The LP relaxation was feasible, but no integer combination satisfied all hard rules simultaneously; "
            "try increasing wall_time_seconds or switching balance rules to soft enforcement."
            if lp_gap_only
            else ""
        )
        failure = GreenfieldBlockFailure(("*", "*"), total, "no_rule_feasible_combination",
            f"No combination of {len(options)} block options satisfies the plant rules "
            f"({detail}) after column generation.{gap_note}")
        return result((), options, failures=(failure,))

    high = max(low, float(coverage_master.j_ch))
    raw_points, audits = [], []
    operations_master = solve_master(options, loads, rows, epsilon_j_ch=low, **master_kwargs)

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
        master = solve_master(options, loads, rows, epsilon_j_ch=epsilon, **master_kwargs)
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

    from production_wheel.homogeneity import polish_frontier_points
    senses = _row_senses(rows, specs)

    if high - low <= 1e-7 * max(1.0, abs(high)):
        # Both anchors coincide: one tradeoff, no epsilon interval to sample.
        point = replace(_restricted(_greenfield_point(1, None, coverage_master, pools)),
                        coverage_anchor_match=True, operations_anchor_match=True)
        polished, extra_opts = polish_frontier_points(
            (point,), pools, population, config, block_pricing_data=data, row_senses=senses
        )
        seen_opt_keys = {(o.block_key, o.partition_hash) for o in options}
        all_options = list(options) + [o for o in extra_opts if (o.block_key, o.partition_hash) not in seen_opt_keys]
        p0 = polished[0]
        return result(polished, all_options, str(p0.portfolio_hash or ""), str(p0.portfolio_hash or ""))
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
    pre_polish = points
    points, extra_opts = polish_frontier_points(
        pre_polish, pools, population, config, block_pricing_data=data, row_senses=senses
    )
    hash_remap = {
        str(old.portfolio_hash): new
        for old, new in zip(pre_polish, points)
        if old.portfolio_hash and new.portfolio_hash
    }
    seen_opt_keys = {(o.block_key, o.partition_hash) for o in options}
    all_options = list(options) + [o for o in extra_opts if (o.block_key, o.partition_hash) not in seen_opt_keys]
    retained = {p.portfolio_hash for p in pre_polish}
    marked, seen = [], set()
    for audit in audits:
        keep = audit.portfolio_hash in retained and audit.portfolio_hash not in seen
        if keep:
            seen.add(audit.portfolio_hash)
            mapped = hash_remap.get(audit.portfolio_hash)
            if mapped is not None and mapped.portfolio_hash != audit.portfolio_hash:
                audit = replace(
                    audit,
                    portfolio_hash=str(mapped.portfolio_hash),
                    actual_j_ch=float(mapped.j_ch),
                    demand_weighted_mean_coverage_days=float(mapped.demand_weighted_mean_coverage_days),
                )
        marked.append(replace(audit, retained_nondominated=keep))
    coverage_point = min(points, key=lambda p: (p.demand_weighted_mean_coverage_days, p.j_ch), default=None)
    coverage_hash = str(coverage_point.portfolio_hash) if coverage_point and coverage_point.portfolio_hash else _portfolio_hash(coverage_master.selected_options)
    operations = min(points, key=lambda p: (p.j_ch, p.demand_weighted_mean_coverage_days), default=None)
    operations_hash = str(operations.portfolio_hash) if operations and operations.portfolio_hash else ""
    return result(points, all_options, coverage_hash, operations_hash, marked)
