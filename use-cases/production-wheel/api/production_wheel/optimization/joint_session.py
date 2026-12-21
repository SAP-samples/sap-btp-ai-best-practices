"""Persistent joint exact-cover model for frontiers whose rules couple SEFI blocks.

When a plant profile has plant-wide rules (``selection_bound``, for example tank
capacities in lots per day) or a preferred line, every SEFI block must be solved
in one model. ``solve_candidate_pools`` rebuilds that model for every frontier
point: candidate preparation, rule coefficients, Pyomo construction and the
transfer to HiGHS. On a plant with about 1.6 million candidates this costs
minutes per point while the solve itself gets seconds.

``JointSolverSession`` builds and transfers the model once. Each solve only
changes the visible ``J_CH`` epsilon, the preferred-line minimum, the objective
and temporary lexicographic locks. The objective tiers, proof labels and result
shape are the same as ``solve_candidate_pools`` for the greenfield modes, so
``build_joint_frontier`` can use either.
"""

from __future__ import annotations

import math
import time
from typing import Iterable, Sequence

import pyomo.environ as pyo
from pyomo.contrib.appsi.base import TerminationCondition

from production_wheel.business_rules import build_sefi_stats, linear_rows
from production_wheel.candidates import CandidateMember, CandidatePool
from production_wheel.schemas import CoverageMode, MatrixMode, RunConfig

from .block_session import _indexes_are_exact_cover, _peak_rss_bytes, _selected_index_axes
from .solver import (
    _LOCK_TOLERANCE,
    BlockSessionMetrics,
    ObjectiveLevel,
    SelectedCandidate,
    SolveResult,
    _SolveSnapshot,
    _candidate_member_keys,
    _configure_solver,
    _eligible_candidates,
    _infeasible_result,
    _linear,
    _member_key,
    _result_class,
    _singleton_warm_start_indexes,
    _solve_once,
    strategy_candidates,
)

# Same slack as ``solve_candidate_pools`` gives the preferred-line minimum.
_PREFERRED_LINE_TOLERANCE = 1e-7
_GREENFIELD_MODES = frozenset({
    CoverageMode.GREENFIELD_COVERAGE,
    CoverageMode.GREENFIELD_OPERATIONS,
    CoverageMode.PARETO,
})


class JointSolverSession:
    """Reuse one APPSI HiGHS model of all blocks and plant rules across frontier solves.

    Args:
        pools: Candidate libraries of every block in the frontier.
        members: Modeled FINIs, each covered exactly once.
        config: Frozen run configuration (rules, matrix mode, preferred line,
            solver limits). Its ``coverage_mode`` is ignored: every ``solve``
            call names its own mode.

    Raises:
        ValueError: duplicate FINI keys, or pools generated under different
            structural settings (same checks as ``solve_candidate_pools``).

    The model holds the exact-cover rows, one row per bound of every
    ``selection_bound`` rule, a ``J_CH`` epsilon row and a preferred-line row;
    the last two are switched on per solve. HiGHS receives a MIP start (a
    valid previous incumbent, else the singleton cover) but no branch-and-bound
    tree reuse is claimed.
    """

    def __init__(
        self,
        pools: Sequence[CandidatePool],
        members: Iterable[CandidateMember],
        config: RunConfig,
    ) -> None:
        """Prepare candidates and rule coefficients, build the model and send it to HiGHS."""

        expected = config.structural_ruleset_fingerprint()
        stale = [pool.block_key for pool in pools if pool.config_fingerprint != expected]
        if stale:
            raise ValueError(
                "candidate pools were generated under different structural settings: "
                f"{stale}"
            )
        self.config = config
        self.members = tuple(sorted(members, key=_member_key))
        member_keys = tuple(_member_key(member) for member in self.members)
        if len(set(member_keys)) != len(member_keys):
            raise ValueError("modeled FINI keys must be unique")
        self.completeness = (
            "complete" if all(pool.completeness == "complete" for pool in pools) else "restricted"
        )
        tick = time.perf_counter()
        eligible = _eligible_candidates(pools, config)
        self._candidate_order_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        # Adds runner-multiple versions of the groups when the cycle stock policy asks.
        sefi_stats = build_sefi_stats(self.members, config, pools=pools)
        self.candidates, self.coefficients = strategy_candidates(
            eligible, self.members, config, pools=pools, sefi_stats=sefi_stats
        )
        self._candidate_index = {
            candidate.candidate_hash: index for index, candidate in enumerate(self.candidates)
        }
        # Plant-rule coefficients as dense vectors, one per bound row.
        self._rule_rows = []
        for row in linear_rows(self.candidates, self.members, config, sefi_stats=sefi_stats):
            values = [row["coefficients"].get(c.candidate_hash, 0.0) for c in self.candidates]
            for bound, lower in ((row["lower"], True), (row["upper"], False)):
                if bound is not None:
                    self._rule_rows.append((row["rule_id"], values, bound, lower))
        self._coefficient_preparation_seconds = time.perf_counter() - tick
        self._total_demand = sum(member.demand_litres for member in self.members)
        self._solver_update_seconds = 0.0
        self._solver_optimize_seconds = 0.0
        self._solver_call_count = 0
        self._model_construction_seconds = 0.0
        self._solver_transfer_seconds = 0.0
        self.model = None
        self.solver = None
        # Results every solve returns without calling HiGHS (structural impossibility).
        self._precheck_status = self._precheck(member_keys)
        if self._precheck_status is None:
            self._build_model(member_keys)

    def _precheck(self, member_keys) -> str | None:
        """Return a status when no exact cover can satisfy the rules, else ``None``.

        ``uncovered_precheck``: some FINI has no candidate (as ``solve_candidate_pools``).
        ``infeasible``: a rule row has no candidate in scope and its bound excludes 0.
        """
        covered = {key for candidate in self.candidates for key in _candidate_member_keys(candidate)}
        if not member_keys or any(key not in covered for key in member_keys):
            return "uncovered_precheck"
        for _, values, bound, lower in self._rule_rows:
            if not any(values) and not (0 >= bound if lower else 0 <= bound):
                return "infeasible"
        return None

    def _build_model(self, member_keys) -> None:
        """Build the Pyomo model once and transfer it to a persistent HiGHS instance."""

        tick = time.perf_counter()
        incidence: dict[tuple[str, str, str], list[int]] = {key: [] for key in member_keys}
        for index, candidate in enumerate(self.candidates):
            for key in _candidate_member_keys(candidate):
                incidence[key].append(index)
        model = pyo.ConcreteModel(name="persistent_joint_candidate_master")
        model.C = pyo.RangeSet(0, len(self.candidates) - 1)
        model.x = pyo.Var(model.C, domain=pyo.Binary)
        model.cover = pyo.ConstraintList()
        for key in member_keys:
            model.cover.add(pyo.quicksum(model.x[index] for index in incidence[key]) == 1)
        model.business_rules = pyo.ConstraintList()
        for _, values, bound, lower in self._rule_rows:
            if any(values):
                expression = _linear(values, model)
                model.business_rules.add(expression >= bound if lower else expression <= bound)
        items = self.coefficients
        model.coverage_expression = pyo.Expression(
            expr=_linear([item.coverage_days * item.group_demand_litres for item in items], model))
        model.j_ch_expression = pyo.Expression(expr=_linear([item.j_ch for item in items], model))
        model.exceeds_filling_roc_expression = pyo.Expression(
            expr=_linear([item.exceeds_filling_roc_cap for item in items], model))
        model.matrix_exception_expression = pyo.Expression(
            expr=_linear([item.matrix_exceptions for item in items], model))
        model.relaxed_group_expression = pyo.Expression(
            expr=_linear([item.relaxed_group for item in items], model))
        model.size_excess_expression = pyo.Expression(
            expr=_linear([item.size_excess for item in items], model))
        self._preferred_values = [
            c.group_demand_litres if c.selected_line == self.config.preferred_line else 0.0
            for c in self.candidates
        ]
        model.preferred_expression = pyo.Expression(expr=_linear(self._preferred_values, model))
        # Rows switched on per solve: their right-hand sides are mutable parameters.
        model.epsilon_limit = pyo.Param(mutable=True, initialize=0.0)
        model.pareto_epsilon = pyo.Constraint(expr=model.j_ch_expression <= model.epsilon_limit)
        model.pareto_epsilon.deactivate()
        model.preferred_minimum = pyo.Param(mutable=True, initialize=0.0)
        model.preferred_line_floor = pyo.Constraint(
            expr=model.preferred_expression >= model.preferred_minimum)
        model.preferred_line_floor.deactivate()
        model.lexicographic_locks = pyo.ConstraintList()
        model.objective = pyo.Objective(expr=model.coverage_expression, sense=pyo.minimize)
        self.model = model
        self._model_construction_seconds = time.perf_counter() - tick
        self.solver = _configure_solver(self.config)
        tick = time.perf_counter()
        self.solver.set_instance(model)
        self._solver_transfer_seconds = time.perf_counter() - tick
        # Every later change is pushed explicitly (as BlockSolverSession does).
        for name in self.solver.update_config:
            setattr(self.solver.update_config, name, False)
        self._loaded_rows = {"pareto_epsilon": False, "preferred_line_floor": False}

    @property
    def metrics(self) -> BlockSessionMetrics:
        """Return cumulative build and solver timings (``model_build_count`` stays 1)."""

        return BlockSessionMetrics(
            candidate_order_seconds=self._candidate_order_seconds,
            coefficient_preparation_seconds=self._coefficient_preparation_seconds,
            model_construction_seconds=self._model_construction_seconds,
            solver_transfer_seconds=self._solver_transfer_seconds,
            solver_update_seconds=self._solver_update_seconds,
            solver_optimize_seconds=self._solver_optimize_seconds,
            model_build_count=1,
            solver_call_count=self._solver_call_count,
            peak_rss_bytes=_peak_rss_bytes(),
        )

    def _set_row(self, name: str, parameter: str, value: float | None) -> None:
        """Switch one optional row on with a new right-hand side, or off when ``value`` is None."""

        tick = time.perf_counter()
        row = getattr(self.model, name)
        if value is None:
            if self._loaded_rows[name]:
                self.solver.remove_constraints([row])
                row.deactivate()
                self._loaded_rows[name] = False
        else:
            getattr(self.model, parameter).set_value(value)
            if self._loaded_rows[name]:
                self.solver.update_params()
            else:
                row.activate()
                self.solver.add_constraints([row])
                self._loaded_rows[name] = True
        self._solver_update_seconds += time.perf_counter() - tick

    def _start_is_valid(self, indexes: frozenset[int], epsilon_limit: float | None,
                        preferred_minimum: float | None) -> bool:
        """Whether a candidate index set satisfies every active row of this solve."""

        if not indexes or not _indexes_are_exact_cover(indexes, self.candidates, self.members):
            return False
        if epsilon_limit is not None and _selected_index_axes(indexes, self.coefficients)[2] > epsilon_limit:
            return False
        if preferred_minimum is not None and sum(self._preferred_values[i] for i in indexes) < preferred_minimum:
            return False
        for _, values, bound, lower in self._rule_rows:
            total = sum(values[i] for i in indexes)
            if (lower and total < bound - 1e-7) or (not lower and total > bound + 1e-7):
                return False
        return True

    def solve(
        self,
        mode: CoverageMode,
        *,
        j_ch_epsilon: float | None = None,
        preferred_line_minimum: float | None = None,
        time_limit_seconds: float | None = None,
        warm_start_candidate_hashes: Iterable[str] = (),
    ) -> SolveResult:
        """Solve one frontier anchor or epsilon point on the persistent model.

        Args:
            mode: ``GREENFIELD_COVERAGE``, ``GREENFIELD_OPERATIONS`` or ``PARETO``.
            j_ch_epsilon: Visible ``J_CH`` cap, required only for ``PARETO``.
            preferred_line_minimum: Litres the preferred line must keep (from the
                coverage anchor), or ``None``.
            time_limit_seconds: HiGHS limit for each objective tier of this solve;
                defaults to the configured ``solver_limits.time_limit_seconds``.
            warm_start_candidate_hashes: A previous incumbent used as MIP start
                when it satisfies every row of this solve.

        Returns:
            ``SolveResult`` with the same tiers, statuses and proof labels as
            ``solve_candidate_pools`` would return for this mode.
        """

        if mode not in _GREENFIELD_MODES:
            raise ValueError("unsupported persistent joint objective")
        if mode is CoverageMode.PARETO:
            if j_ch_epsilon is None or not math.isfinite(j_ch_epsilon) or j_ch_epsilon < 0:
                raise ValueError("PARETO mode requires a finite non-negative J_CH epsilon")
        elif j_ch_epsilon is not None:
            raise ValueError("J_CH epsilon is valid only in PARETO mode")
        if self._precheck_status is not None:
            return _infeasible_result(
                completeness=self.completeness, candidate_count=len(self.candidates),
                status=self._precheck_status, termination="not_solved", epsilon_j_ch=j_ch_epsilon)

        epsilon_limit = (None if j_ch_epsilon is None else
                         j_ch_epsilon + _LOCK_TOLERANCE * max(1.0, abs(j_ch_epsilon)))
        preferred_floor = (None if preferred_line_minimum is None else
                           preferred_line_minimum - _PREFERRED_LINE_TOLERANCE)
        self._set_row("pareto_epsilon", "epsilon_limit", epsilon_limit)
        self._set_row("preferred_line_floor", "preferred_minimum", preferred_floor)
        self.solver.config.time_limit = (
            self.config.solver_limits.time_limit_seconds if time_limit_seconds is None else time_limit_seconds)

        hashes = tuple(warm_start_candidate_hashes)
        previous = (frozenset(self._candidate_index[h] for h in hashes)
                    if hashes and all(h in self._candidate_index for h in hashes) else frozenset())
        if self._start_is_valid(previous, epsilon_limit, preferred_floor):
            start, warm_start_kind = previous, "previous_incumbent"
        else:
            start = _singleton_warm_start_indexes(self.candidates, self.members)
            warm_start_kind = "singleton" if start else "none"
        for index in self.model.C:
            self.model.x[index].value = float(index in start)

        levels: list[ObjectiveLevel] = []
        last: _SolveSnapshot | None = None

        def solve_and_lock(name: str, expression: object, divisor: float = 1.0) -> bool:
            """Solve one tier, record it and lock its optimum for the next tiers."""

            nonlocal last
            last = self._solve_expression(expression)
            if not last.feasible:
                return False
            optimum = float(last.incumbent)
            levels.append(ObjectiveLevel(
                name, optimum / divisor, last.tier_termination,
                None if last.bound is None else last.bound / divisor,
                last.gap, last.wallclock_seconds))
            if not last.optimal:
                return False
            self._add_lock(expression, optimum)
            return True

        try:
            # Tier order mirrors solve_candidate_pools for the greenfield modes.
            if (
                self.config.cycle_stock_policy.enforce_group_filling_roc
                and any(item.exceeds_filling_roc_cap for item in self.coefficients)
            ):
                solve_and_lock("exceeds_filling_roc_groups", self.model.exceeds_filling_roc_expression)
            if (last is None or last.optimal) and self.config.preferred_line:
                solve_and_lock("preferred_line_demand_litres", -self.model.preferred_expression, -1.0)
            matrix_tier_not_required = False
            if (last is None or last.optimal) and self.config.matrix_mode is MatrixMode.DIAGNOSTIC:
                if any(item.matrix_exceptions for item in self.coefficients):
                    solve_and_lock("matrix_exception_pairs", self.model.matrix_exception_expression)
                else:
                    matrix_tier_not_required = True
            stopped = last is not None and not last.optimal
            coverage_tier = ("demand_weighted_mean_coverage_days", self.model.coverage_expression,
                             self._total_demand)
            j_ch_tier = ("j_ch", self.model.j_ch_expression, 1.0)
            business = ((j_ch_tier, coverage_tier) if mode is CoverageMode.GREENFIELD_OPERATIONS
                        else (coverage_tier, j_ch_tier))
            if not stopped:
                for name, expression, divisor in business:
                    if not solve_and_lock(name, expression, divisor):
                        stopped = True
                        break
            if not stopped:
                for name, expression, required in (
                    ("relaxed_group_count", self.model.relaxed_group_expression,
                     any(item.relaxed_group for item in self.coefficients)),
                    ("group_size_total_excess", self.model.size_excess_expression,
                     any(item.size_excess for item in self.coefficients)),
                ):
                    if not required:
                        levels.append(ObjectiveLevel(name, 0.0, "not_required"))
                    elif not solve_and_lock(name, expression):
                        stopped = True
                        break
            if matrix_tier_not_required:
                levels.append(ObjectiveLevel("matrix_exception_pairs", 0.0, "not_required"))
            return self._result(last, stopped, levels, start, warm_start_kind, j_ch_epsilon)
        finally:
            self._clear_locks()

    def _result(self, last, stopped, levels, start, warm_start_kind, j_ch_epsilon) -> SolveResult:
        """Build the SolveResult exactly as ``solve_candidate_pools`` does."""

        if last is None or not last.feasible:
            return _infeasible_result(
                completeness=self.completeness, candidate_count=len(self.candidates),
                status=("infeasible" if last is not None and last.termination in {
                    TerminationCondition.infeasible, TerminationCondition.infeasibleOrUnbounded}
                    else "no_incumbent"),
                termination="unknown" if last is None else last.termination.name,
                warm_start_kind=warm_start_kind, warm_start_group_count=len(start),
                epsilon_j_ch=j_ch_epsilon)
        selected_indexes = tuple(index for index, value in sorted(last.primals.items()) if value > 0.5)
        selected = tuple(SelectedCandidate(self.candidates[i], self.coefficients[i]) for i in selected_indexes)
        levels.append(ObjectiveLevel(
            "stable_candidate_rank_diagnostic",
            float(sum(self.coefficients[i].stable_rank for i in selected_indexes)),
            "deterministic_selection"))
        optimal = last.optimal and not stopped
        primary = levels[0] if levels else None
        return SolveResult(
            status="optimal" if optimal else "feasible_limit",
            termination_condition=last.tier_termination,
            has_incumbent=True,
            result_class=_result_class(self.completeness, optimal, last.gap),
            selected=selected,
            objective_levels=tuple(levels),
            primary_objective=primary.value if primary else None,
            primary_best_bound=primary.best_bound if primary else None,
            primary_relative_gap=primary.relative_gap if primary else None,
            incumbent_objective=last.incumbent,
            best_bound=last.bound,
            relative_gap=0.0 if optimal else last.gap,
            candidate_count=len(self.candidates),
            pool_completeness=self.completeness,
            solver_method="pyomo_appsi_highs_persistent_joint",
            warm_start_kind=warm_start_kind,
            warm_start_group_count=len(start),
            epsilon_j_ch=j_ch_epsilon,
            session_metrics=self.metrics,
        )

    def _add_lock(self, expression: object, optimum: float) -> None:
        """Add one scale-aware lexicographic lock to Pyomo and HiGHS."""

        tick = time.perf_counter()
        tolerance = _LOCK_TOLERANCE * max(1.0, abs(optimum))
        constraint = self.model.lexicographic_locks.add(expression <= optimum + tolerance)
        self.solver.add_constraints([constraint])
        self._solver_update_seconds += time.perf_counter() - tick

    def _clear_locks(self) -> None:
        """Remove every lock of the finished solve so none leaks into the next point."""

        constraints = list(self.model.lexicographic_locks.values())
        if not constraints:
            return
        tick = time.perf_counter()
        self.solver.remove_constraints(constraints)
        self.model.lexicographic_locks.clear()
        self._solver_update_seconds += time.perf_counter() - tick

    def _solve_expression(self, expression: object) -> _SolveSnapshot:
        """Set the objective explicitly and solve the persistent instance."""

        tick = time.perf_counter()
        self.model.objective.set_value(expression)
        self.solver.set_objective(self.model.objective)
        self._solver_update_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        snapshot = _solve_once(self.model, self.solver)
        self._solver_optimize_seconds += time.perf_counter() - tick
        self._solver_call_count += 1
        return snapshot
