"""Sample constrained Pareto points using one persistent joint candidate master.

Solve budget (see ``docs/run-budget.md``):

- With a run deadline (the worker always passes one), the solves may use all
  the time left until that deadline. Each request (anchor, schedule point or
  top-up) gets an equal share of the time still left, divided over the
  requests still to solve, so one slow solve cannot take the whole budget.
- Without a deadline (tests, scripts), the solves share ``total_seconds`` as
  before.

Each request solves at most ``JOINT_OBJECTIVE_TIERS`` objective tiers, so one
tier gets at most a sixth of its request's share.
"""

from dataclasses import replace
import time

from production_wheel.deadline import TimeLimitReached, now, passed
from production_wheel.optimization.joint_session import JointSolverSession
from production_wheel.schemas import CoverageMode

# The joint master solves at most six lexicographic objective tiers per request.
JOINT_OBJECTIVE_TIERS = 6
# Smallest remaining budget used for a solve: a solve past the budget still
# runs (with a tiny limit) so an anchor returns at least its MIP start.
MINIMUM_REMAINING_SECONDS = 0.001


def joint_tier_seconds(remaining_seconds, requests_left, tier_cap_seconds):
    """Time limit of each objective tier of the next joint solve.

    Args:
        remaining_seconds: Solve budget still left (seconds, positive).
        requests_left: Solve requests still to run, this one included
            (values below one count as one).
        tier_cap_seconds: Upper limit per tier (stage limit or the configured
            solver time limit).

    Returns:
        ``min(tier_cap_seconds, remaining_seconds / requests_left / 6)``.
    """
    share = remaining_seconds / max(int(requests_left), 1)
    return min(tier_cap_seconds, share / JOINT_OBJECTIVE_TIERS)


def build_joint_frontier(pools, members, config, *, point_count=30,
                         total_seconds=None, stage_seconds=None, exponent=2.0, progress=None,
                         minimum_point_count=30, deadline=None):
    """Solve coupled rules without assuming independent block optima or singletons.

    Inputs are generated libraries and canonical members. Outputs retain each
    selected block partition for the normal result bundle. Proof applies to the
    complete/restricted joint library, never to a fabricated block decomposition.
    Like the greenfield master, top-up solves split the widest schedule-space gap
    until ``min(minimum_point_count, point_count)`` points are retained, no open
    gap remains, the deadline passes, or ``2 * target`` extra solves were spent.

    The joint model (candidates, plant-rule coefficients, HiGHS instance) is
    built once in a ``JointSolverSession`` before the budget clock starts; each
    point then only changes the epsilon, objective and locks. Every solve gets
    the best earlier incumbent that satisfies its rows as MIP start.

    ``deadline`` is the optional run deadline (``time.monotonic()`` value).
    With a deadline the solve budget is the time left until it (not
    ``total_seconds``), spread over the requests still to solve: anchors plus
    schedule points first, then the missing retained points for top-ups. Epsilon
    points that no longer fit are skipped and the result is marked
    ``time_limited``. If the deadline passes during the model build,
    ``TimeLimitReached`` is raised (no solve has run, nothing to publish).
    Without a deadline the solves share ``total_seconds`` (default: the
    configured suite time limit), each solve taking up to the remaining budget.

    Returns:
        ``GreenfieldFrontierResult`` with ``block_execution_mode``
        ``joint_candidate_master``; its ``per_block_total_seconds`` keeps the
        configured ``total_seconds`` (the run's per-SEFI budget), which bounds
        the solves only when no deadline is given.
    """
    from production_wheel.pareto import (GreenfieldFrontierResult, ParetoPoint,
        GreenfieldBlockFailure, GreenfieldGlobalSolveAudit, _block_option,
        _portfolio_hash, _selected_axes, _nondominated_points, _low_epsilon_budgets,
        _next_top_up_budget)

    started = time.monotonic()
    run_deadline = deadline
    session = JointSolverSession(pools, members, config)
    if passed(run_deadline):
        raise TimeLimitReached("The run time limit was reached while the joint rule model was built. "
                               "Increase wall_time_seconds.")
    # Model preparation is additional to the solve budget (see the docstring).
    # Same clock as the run deadline (production_wheel.deadline). Under a run
    # deadline the solves may use all the time left; total_seconds is the
    # per-SEFI budget of the block search and does not bound this path then.
    if run_deadline is not None:
        deadline = run_deadline
    else:
        deadline = now() + (total_seconds or config.solver_limits.suite_time_limit_seconds)
    tier_cap = stage_seconds or config.solver_limits.time_limit_seconds
    points, options, audits = [], {}, []
    preferred_minimum = None

    def warm_start(mode, epsilon):
        """Selected candidate hashes of the best earlier point this solve can start from."""
        if mode is CoverageMode.GREENFIELD_OPERATIONS:
            usable = list(points)
            key = lambda p: (p.j_ch, p.demand_weighted_mean_coverage_days)
        elif epsilon is not None:
            usable = [p for p in points if p.j_ch <= epsilon]
            key = lambda p: (p.demand_weighted_mean_coverage_days, p.j_ch)
        else:
            usable = []
        if not usable:
            return ()
        return tuple(s.candidate.candidate_hash for s in min(usable, key=key).selected)

    def solve(mode, epsilon=None, requests_left=1):
        """Run one bounded joint solve, preserving all frozen rule settings.

        Args:
            mode: Objective of this request (coverage, operations or PARETO).
            epsilon: ``J_CH`` budget of a PARETO request.
            requests_left: Requests still to solve, this one included. Used
                only under a run deadline, to spread the time left; without
                one each solve may use the whole remaining budget (as before).

        Returns:
            The session's ``SolveResult``.
        """
        remaining = max(deadline - now(), MINIMUM_REMAINING_SECONDS)
        share_count = requests_left if run_deadline is not None else 1
        limit = joint_tier_seconds(remaining, share_count, tier_cap)
        return session.solve(mode, j_ch_epsilon=epsilon, preferred_line_minimum=preferred_minimum,
            time_limit_seconds=limit, warm_start_candidate_hashes=warm_start(mode, epsilon))

    def retain(solved, source, epsilon=None):
        """Record selected definitions, actual KPI axes and solver proof evidence."""
        if not solved.has_incumbent:
            return None
        proof = ("runtime-limited" if solved.status != "optimal" else
            "exact" if all(p.completeness == "complete" for p in pools) else "restricted-library")
        selected_options = []
        for pool in pools:
            selected = tuple(s for s in solved.selected if s.candidate.block_key == pool.block_key)
            option = _block_option(pool, replace(solved, selected=selected), source)
            option = replace(option, proof_scope=proof)
            options[(option.block_key, option.partition_hash)] = option
            selected_options.append(option)
        numerator, demand, j_ch = _selected_axes(solved.selected)
        identity = _portfolio_hash(selected_options)
        classified = replace(solved, result_class=f"greenfield-{proof}",
            solver_method="pyomo_appsi_highs_joint_candidate_master")
        point = ParetoPoint(point_index=len(points) + 1, epsilon_j_ch=epsilon,
            status=solved.status, result_class=classified.result_class,
            selected=solved.selected, maximum_coverage_days=max(s.coefficients.coverage_days for s in solved.selected),
            j_ch=j_ch, portfolio_hash=identity, source_scenarios=(source,),
            termination_condition=solved.termination_condition, relative_gap=solved.relative_gap,
            solver_method=classified.solver_method, frontier_label="greenfield_frontier_over_joint_candidate_library",
            demand_weighted_mean_coverage_days=numerator / demand, proof_scope=proof,
            block_option_count=len(selected_options), solve_result=classified)
        points.append(point)
        if progress:
            progress("joint_frontier", len(points), point_count)
        return point

    # Planned requests: two anchors plus the schedule points between them
    # (``_low_epsilon_budgets`` returns ``point_count`` budgets, anchors included).
    planned_schedule = max(point_count - 2, 0)
    coverage_solve = solve(CoverageMode.GREENFIELD_COVERAGE, requests_left=2 + planned_schedule)
    coverage = retain(coverage_solve, "joint_coverage_anchor")
    if coverage and config.preferred_line:
        preferred_minimum = sum(s.candidate.group_demand_litres for s in coverage.selected
            if s.candidate.selected_line == config.preferred_line)
    operations = retain(solve(CoverageMode.GREENFIELD_OPERATIONS, requests_left=1 + planned_schedule),
                        "joint_operations_anchor")
    def audit(index, position, epsilon, point, kind="schedule"):
        """Record one epsilon request and the portfolio it returned."""
        audits.append(GreenfieldGlobalSolveAudit(index, position, exponent,
            epsilon, point.j_ch, point.demand_weighted_mean_coverage_days,
            point.portfolio_hash, point.status, point.termination_condition,
            point.solve_result.primary_relative_gap, point.relative_gap, point.proof_scope,
            request_kind=kind))

    target = min(minimum_point_count, point_count)
    cut = False
    if coverage and operations and coverage.j_ch > operations.j_ch + 1e-7:
        schedule = _low_epsilon_budgets(operations.j_ch, coverage.j_ch, point_count, exponent)[1:-1]
        for index, epsilon in enumerate(schedule, 1):
            if now() >= deadline:
                cut = True
                break
            point = retain(solve(CoverageMode.PARETO, epsilon, requests_left=len(schedule) - index + 1),
                           f"joint_epsilon_{index}", epsilon)
            if point:
                audit(index, index / (point_count - 1), epsilon, point)
        retained, cleared, extra = _nondominated_points(points), [], 0
        while len(retained) < target and extra < 2 * target and now() < deadline:
            step = _next_top_up_budget([float(p.j_ch) for p in retained], operations.j_ch,
                coverage.j_ch, exponent, cleared)
            if step is None:
                break
            position, epsilon = step
            extra += 1
            # Top-ups: one request per retained point still missing.
            point = retain(solve(CoverageMode.PARETO, epsilon, requests_left=target - len(retained)),
                           f"joint_top_up_{extra}", epsilon)
            if point:
                audit(point_count - 1 + extra, position, epsilon, point, "top_up")
            refreshed = _nondominated_points(points)
            if len(refreshed) <= len(retained):
                cleared.append(position)
            retained = refreshed
    retained = _nondominated_points(points)
    hashes = {p.portfolio_hash for p in retained}
    audits = tuple(replace(a, retained_nondominated=a.portfolio_hash in hashes) for a in audits)
    # Only the run deadline makes a partial result; the solve budget is the normal
    # limit. Top-up solves cut by the deadline also leave the frontier short.
    time_limited = passed(run_deadline) and (cut or len(retained) < target)
    failures = () if retained else (GreenfieldBlockFailure(("*", "*"),
        sum(len(p.candidates) for p in pools), coverage_solve.status,
        f"Joint rule master has no incumbent: {coverage_solve.termination_condition}"),)
    return GreenfieldFrontierResult(config, tuple(pools), tuple(members), tuple(options.values()), retained,
        coverage.portfolio_hash if coverage else "", operations.portfolio_hash if operations else "",
        time.monotonic() - started, per_block_stage_seconds=stage_seconds,
        per_block_total_seconds=total_seconds, block_failures=failures,
        block_execution_mode="joint_candidate_master", global_epsilon_exponent=exponent,
        global_solve_audits=audits, minimum_point_count=target,
        frontier_shortfall=len(retained) < target, time_limited=time_limited,
        time_limit_detail=(f"The time limit stopped the joint frontier after {len(points)} solves."
                           if time_limited else ""))
