"""Reproduce a workspace optimizer run locally and time each phase (read-only on HANA).

The script never writes to HANA. It loads the frozen run (request, plant profile,
budget) and its dataset, regenerates the candidate pools exactly as the worker
does, caches them to a local directory, and then times the frontier phase with a
breakdown of the joint model build (candidate preparation, plant-rule rows, model
construction, transfer to HiGHS) and of every solve on it. The cache holds customer data: keep it
outside the repository (for example in a temporary directory).

Examples (from api/):
    # 1. Generate and cache the candidate pools of a run (slow: same work as the worker)
    PYTHONPATH=. ../.venv/bin/python scripts/reproduce_run.py generate RUN_ID --cache-dir /tmp/run_cache

    # 2. Time the frontier phase from the cache; stop after 2 master solves
    PYTHONPATH=. ../.venv/bin/python scripts/reproduce_run.py frontier --cache-dir /tmp/run_cache --max-solves 2

    # 3. Same, overriding per_block_total_seconds (seconds per SEFI; without a
    #    deadline it is also the joint path's whole budget and the basis of the
    #    plant-rule price-loop budget, see docs/run-budget.md)
    PYTHONPATH=. ../.venv/bin/python scripts/reproduce_run.py frontier --cache-dir /tmp/run_cache --total-seconds 1800

    # 4. Simulate a run deadline 900 s after the frontier phase starts (partial
    #    result); the joint path and the price loop then use the time left to it
    PYTHONPATH=. ../.venv/bin/python scripts/reproduce_run.py frontier --cache-dir /tmp/run_cache --deadline-seconds 900
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

from tqdm import tqdm

from production_wheel.deadline import TimeLimitReached

CACHE_FILE = "pools.pkl"


class StopAfterSolves(Exception):
    """Raised by the timing wrapper to end the frontier after the requested number of solves."""


def load_run(run_id):
    """Read the frozen run, its compiled request and inputs from HANA (no writes).

    Args:
        run_id: Workspace run identifier.

    Returns:
        ``(run, compiled)`` where ``compiled`` has ``inputs``, ``config`` and ``filter_pools``.
    """
    from app.workspace.dependencies import get_service

    service = get_service()
    run = service.get_run(run_id)
    compiled = service.compiled_draft(run)
    return run, compiled


def generate(args):
    """Regenerate the run's candidate pools, print per-block sizes and cache them.

    Args:
        args: Parsed CLI arguments with ``run_id`` and ``cache_dir``.
    """
    from production_wheel.candidates.generation import generate_candidate_pools

    run, compiled = load_run(args.run_id)
    config = compiled.config
    members = compiled.inputs.members_for(config)
    bars = {}

    def progress(stage, current, total):
        """Show one tqdm bar per generation stage."""
        bar = bars.get(stage)
        if bar is None:
            bar = bars[stage] = tqdm(total=total, desc=stage[:40], leave=stage == "blocks")
        bar.total, bar.n = total, current
        bar.refresh()

    started = time.monotonic()
    pools = generate_candidate_pools(members, compiled.inputs.production_versions, config, progress,
                                     compiled.inputs.baseline_evidence_members or None)
    pools = compiled.filter_pools(pools)
    elapsed = time.monotonic() - started
    for bar in bars.values():
        bar.close()
    sizes = sorted(((len(p.candidates), p.block_key, p.completeness) for p in pools), reverse=True)
    print(f"\nGeneration: {elapsed:.0f} s, {len(pools)} blocks, {len(members)} FINIs, "
          f"{sum(s[0] for s in sizes)} candidates in total")
    print("Largest blocks:", [(s[1][1], s[0], s[2]) for s in sizes[:10]])
    print("Rules:", [r.constraint_id for r in config.business_rules])
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / CACHE_FILE, "wb") as handle:
        pickle.dump({"run_id": args.run_id, "budget": run["budget"], "config": config,
                     "members": tuple(members), "pools": tuple(pools),
                     "generation_seconds": elapsed}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Cached to {cache / CACHE_FILE}")


def frontier(args):
    """Run the frontier phase from the cache, timing the joint model build and each solve.

    Args:
        args: Parsed CLI arguments with ``cache_dir``, ``max_solves`` and ``total_seconds``.

    Only the joint path (plant-wide rules or a preferred line) goes through
    ``JointSolverSession``; a run without such rules prints only the total time.
    """
    from production_wheel import pareto
    from production_wheel.optimization import joint_session

    with open(Path(args.cache_dir) / CACHE_FILE, "rb") as handle:
        cached = pickle.load(handle)
    budget, config = cached["budget"], cached["config"]
    session_class = joint_session.JointSolverSession
    original_init, original_solve = session_class.__init__, session_class.solve
    solves = []

    def timed_init(self, *init_args, **init_kwargs):
        """Time the one-off model build and print its breakdown."""
        started = time.monotonic()
        original_init(self, *init_args, **init_kwargs)
        metrics = self.metrics
        print(json.dumps({"joint_model_build_s": round(time.monotonic() - started, 1),
                          "candidates": len(self.candidates),
                          "candidate_order_s": round(metrics.candidate_order_seconds, 1),
                          "coefficients_and_rule_rows_s": round(metrics.coefficient_preparation_seconds, 1),
                          "model_construction_s": round(metrics.model_construction_seconds, 1),
                          "transfer_to_highs_s": round(metrics.solver_transfer_seconds, 1),
                          "peak_rss_gb": round(metrics.peak_rss_bytes / 1e9, 2)}), flush=True)

    def timed_solve(self, mode, **solve_kwargs):
        """Time one solve on the persistent model; stop after ``max_solves`` solves."""
        if args.max_solves and len(solves) >= args.max_solves:
            raise StopAfterSolves()
        before = self.metrics
        started = time.monotonic()
        result = original_solve(self, mode, **solve_kwargs)
        after = self.metrics
        record = {"mode": mode.value, "epsilon": solve_kwargs.get("j_ch_epsilon"),
                  "time_limit_per_tier": round(solve_kwargs.get("time_limit_seconds") or 0, 1),
                  "warm_start": result.warm_start_kind, "status": result.status,
                  "total_s": round(time.monotonic() - started, 1),
                  "highs_s": round(after.solver_optimize_seconds - before.solver_optimize_seconds, 1),
                  "updates_s": round(after.solver_update_seconds - before.solver_update_seconds, 1),
                  # HiGHS's own run time per tier; the rest of total_s is Python work
                  # over every variable (MIP start, result loading, integrity check).
                  "tiers": [(level.name, level.termination_condition, level.relative_gap,
                             None if level.wallclock_seconds is None else round(level.wallclock_seconds, 1))
                            for level in result.objective_levels],
                  "coverage_days": round(sum(s.coefficients.coverage_days * s.coefficients.group_demand_litres
                                             for s in result.selected) / max(1e-9, sum(
                                                 s.coefficients.group_demand_litres for s in result.selected)), 3)
                  if result.has_incumbent else None,
                  "j_ch": round(sum(s.coefficients.j_ch for s in result.selected), 3) if result.has_incumbent else None}
        solves.append(record)
        print(json.dumps(record), flush=True)
        return result

    session_class.__init__, session_class.solve = timed_init, timed_solve
    total_seconds = args.total_seconds or budget["per_block_total_seconds"]
    bar = tqdm(total=budget["frontier_points"], desc="frontier points")

    stages = {}

    def progress(stage, current, total):
        """Advance the bar and log when each stage first appears (seconds since start)."""
        if stage not in stages:
            stages[stage] = round(time.monotonic() - started, 1)
            tqdm.write(json.dumps({"stage_started": stage, "at_s": stages[stage]}))
        if stage in ("block_frontier", "pricing_models"):
            # Every completion, to see where a deadline cut lands.
            tqdm.write(json.dumps({"completed": stage, "count": current, "of": total,
                                   "at_s": round(time.monotonic() - started, 1)}))
        bar.total, bar.n = total, current
        bar.set_description(stage[:40])
        bar.refresh()

    started = time.monotonic()
    # Optional run deadline, as the worker passes it (see production_wheel.deadline).
    deadline = started + args.deadline_seconds if args.deadline_seconds else None
    try:
        result = pareto.build_greenfield_frontier(
            cached["pools"], cached["members"], config,
            point_count=budget["frontier_points"],
            block_option_count=budget["block_options_per_block"],
            per_block_total_seconds=total_seconds,
            block_worker_count=budget["block_workers"],
            global_epsilon_exponent=budget["global_epsilon_exponent"],
            minimum_point_count=budget.get("min_frontier_points", 15),
            progress=progress, deadline=deadline)
        outcome = f"finished: {len(result.points)} points retained"
        report_result(result, cached["members"], config)
    except StopAfterSolves:
        outcome = f"stopped after {args.max_solves} solves"
    except TimeLimitReached as error:
        outcome = f"failed at the simulated deadline (wall_time_limit): {error}"
    bar.close()
    print(f"\nFrontier phase {outcome} in {time.monotonic() - started:.0f} s "
          f"(frontier budget {total_seconds} s; generation took {cached['generation_seconds']:.0f} s)")


def report_result(result, members, config):
    """Print the execution mode, options by source, failures and each point's KPIs and rule loads.

    Args:
        result: ``GreenfieldFrontierResult`` of the frontier phase.
        members: Modeled FINIs (for the rule measures).
        config: Run configuration with the plant rules.
    """
    from collections import Counter
    from production_wheel.business_rules import linear_rows

    sources = Counter(option.source.rstrip("0123456789").rstrip("_") for option in result.block_options)
    print(json.dumps({"execution_mode": result.block_execution_mode, "options_by_source": dict(sources),
                      "failures": [f"{f.error_type}: {f.error_message}" for f in result.block_failures],
                      "time_limited": result.time_limited, "time_limit_detail": result.time_limit_detail}))
    for point in sorted(result.points, key=lambda item: item.j_ch):
        candidates = [item.candidate for item in point.selected]
        loads = {row["rule_id"]: round(sum(row["coefficients"].values()), 3)
                 for row in linear_rows(candidates, members, config)}
        print(json.dumps({"point": point.point_index, "coverage_days": round(point.demand_weighted_mean_coverage_days, 3),
                          "j_ch": round(point.j_ch, 3), "groups": len(point.selected),
                          "proof": point.proof_scope, "rule_loads": loads}))


def main():
    """Parse the sub-command and run it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="Regenerate and cache candidate pools of a run")
    gen.add_argument("run_id")
    gen.add_argument("--cache-dir", required=True)
    front = sub.add_parser("frontier", help="Time the frontier phase from the cache")
    front.add_argument("--cache-dir", required=True)
    front.add_argument("--max-solves", type=int, default=0, help="Stop after this many master solves (0 = no limit)")
    front.add_argument("--total-seconds", type=float, default=None, help=("per_block_total_seconds (per SEFI); default is the run's value. Without "
                             "--deadline-seconds it also bounds the joint path and the price loop"))
    front.add_argument("--deadline-seconds", type=float, default=None,
                       help="Simulated run deadline, seconds after the frontier phase starts (partial result)")
    args = parser.parse_args()
    {"generate": generate, "frontier": frontier}[args.command](args)


if __name__ == "__main__":
    main()
