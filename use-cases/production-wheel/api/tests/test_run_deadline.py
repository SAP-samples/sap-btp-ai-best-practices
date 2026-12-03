"""Run deadline: partial results instead of a killed run.

Covers the deadline helpers and publication reserve, the singleton fallback of
unstarted blocks, a per-block frontier cut after its first block (valid bundle,
marked ``time_limited``), the rule-coupled path cut before its price loop, the
joint path cut after its anchors, the clear failure when generation used the
whole time, the ``wall_time_limit`` failure classification, the worker's
deadline computation and its grace for a run that is already publishing.

The deadline clock (``production_wheel.deadline._clock``) is replaced by a
controllable value; each test moves it past the deadline from a progress
callback, at a known point of the search.
"""

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from production_wheel import deadline as deadline_module
from production_wheel.coupled.frontier import build_coupled_frontier
from production_wheel.deadline import TimeLimitReached, clamp_seconds, publication_reserve_seconds
from production_wheel.greenfield_reporting import (validate_greenfield_frontier_artifacts,
                                                   write_greenfield_frontier_artifacts)
from production_wheel.joint_frontier import build_joint_frontier
from production_wheel.pareto import (DEADLINE_FALLBACK_SOURCE, _build_one_greenfield_block_options,
                                     build_greenfield_frontier)
from production_wheel.result_bundle import build_result_bundle
from production_wheel.scenarios import run_greenfield_frontier
from test_business_rules import fixture_records, tank_capacity_rule
from test_coupled_frontier import BLOCKS, coupled_case, small_tank_load, two_tank_inputs


class FakeClock:
    """Controllable monotonic clock for ``production_wheel.deadline``."""

    def __init__(self, now=1000.0):
        """Start at ``now`` seconds."""
        self.now = now

    def __call__(self):
        """Return the current fake time."""
        return self.now


@pytest.fixture
def clock(monkeypatch):
    """Replace the deadline clock; tests move ``clock.now`` past the deadline."""
    fake = FakeClock()
    monkeypatch.setattr(deadline_module, "_clock", fake)
    return fake


def advance_on(clock, stage, after=1, by=10_000.0):
    """Progress callback that jumps the clock forward once ``stage`` reached ``after``."""
    def progress(name, current, total):
        """Move the clock when the watched stage reports ``after`` completions."""
        if name == stage and current >= after:
            clock.now += by
    return progress


def valid_bundle(result):
    """Whether a frontier result passes the artifact validation used for publication."""
    inputs = two_tank_inputs()
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "frontier"
        rows = [{**record, "model_status": "modeled"} for record in fixture_records(BLOCKS)]
        write_greenfield_frontier_artifacts(output, rows, inputs.production_versions, result)
        return validate_greenfield_frontier_artifacts(output)


def test_publication_reserve_and_clamp():
    """Reserve is 10 % of the wall time within 5-15 minutes and at most half of it."""
    assert publication_reserve_seconds(3600) == 360
    assert publication_reserve_seconds(7200) == 720
    assert publication_reserve_seconds(172800) == 900
    assert publication_reserve_seconds(60) == 30
    assert clamp_seconds(120.0, None) == 120.0


def test_unstarted_block_gets_exact_singleton_fallback(clock):
    """A block that starts after the deadline keeps one FINI per group, solved without HiGHS."""
    pools, members, config = coupled_case([])
    pool = next(p for p in pools if p.block_key == ("P", "S"))
    block_members = [m for m in members if m.block_key == pool.block_key]
    options, audits, session = _build_one_greenfield_block_options(
        pool, block_members, config, option_count=5, stage_seconds=10, deadline=clock.now - 1)
    assert options and all(o.source == DEADLINE_FALLBACK_SOURCE for o in options)
    for option in options:
        assert all(len(s.candidate.member_ids) == 1 for s in option.selected)
        assert sorted(s.candidate.member_ids[0] for s in option.selected) == sorted(m.fini_id for m in block_members)
        assert option.proof_scope == "runtime-limited"
    assert [a.request_kind for a in audits] == ["deadline_fallback"]
    assert session.metrics.solver_call_count == 0


def test_block_frontier_cut_after_first_block_publishes_partial_result(clock):
    """The second block gets the fallback; the frontier is valid and marked time limited."""
    pools, members, config = coupled_case([])
    result = build_greenfield_frontier(pools, members, config, point_count=3, block_option_count=3,
                                       per_block_total_seconds=10, block_worker_count=1,
                                       progress=advance_on(clock, "block_frontier"),
                                       deadline=clock.now + 3600)
    assert result.time_limited and result.points
    assert "1 of 2 SEFIs" in result.time_limit_detail
    fallback = {o.block_key for o in result.block_options if o.source == DEADLINE_FALLBACK_SOURCE}
    assert fallback == {("P", "T")}
    bundle = build_result_bundle(result, two_tank_inputs())
    assert bundle.metadata["time_limited"] and bundle.metadata["complete"]
    assert bundle.metadata["integrity_valid"]
    verification = valid_bundle(result)
    assert verification["valid"], verification.get("errors")


def test_no_optimized_block_raises_time_limit(clock):
    """A deadline already passed before the block search would publish only singletons: fail."""
    pools, members, config = coupled_case([])
    with pytest.raises(TimeLimitReached, match="before any SEFI was optimized"):
        build_greenfield_frontier(pools, members, config, point_count=3, block_option_count=3,
                                  per_block_total_seconds=10, block_worker_count=1,
                                  deadline=clock.now - 1)


def test_generation_past_deadline_fails_clearly(clock):
    """Candidate generation that ends after the deadline raises before any block search."""
    _, _, config = coupled_case([])
    with pytest.raises(TimeLimitReached, match="candidate generation"):
        run_greenfield_frontier(two_tank_inputs(), config, point_count=3, block_option_count=3,
                                per_block_total_seconds=10, block_worker_count=1, deadline=clock.now - 1)


def test_coupled_frontier_skips_price_loop_at_deadline_and_keeps_rules(clock):
    """The price loop stops at the deadline; masters still return rule-feasible points."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    result = build_coupled_frontier(pools, members, config, point_count=3, block_option_count=3,
                                    per_block_total_seconds=10, block_worker_count=1,
                                    large_block_candidate_threshold=1,
                                    progress=advance_on(clock, "pricing_models", after=len(BLOCKS)),
                                    deadline=clock.now + 3600)
    assert result.time_limited and result.points
    assert "price loop" in result.time_limit_detail
    assert not any(o.source.startswith("priced_") for o in result.block_options)
    for point in result.points:
        assert small_tank_load(point.selected, members, config) <= 1e6


def test_coupled_frontier_without_deadline_is_not_time_limited():
    """Without a deadline nothing is marked partial."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    result = build_coupled_frontier(pools, members, config, point_count=3, block_option_count=3,
                                    per_block_total_seconds=10, block_worker_count=1,
                                    large_block_candidate_threshold=1)
    assert not result.time_limited and result.time_limit_detail == ""


def test_joint_frontier_cut_after_anchors_keeps_found_points(clock):
    """Epsilon points that no longer fit are skipped; the anchors are published."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    complete = build_joint_frontier(pools, members, config, point_count=5, total_seconds=60,
                                    deadline=clock.now + 3600)
    assert not complete.time_limited and len(complete.points) == 3
    result = build_joint_frontier(pools, members, config, point_count=5, total_seconds=60,
                                  progress=advance_on(clock, "joint_frontier", after=2),
                                  deadline=clock.now + 3600)
    assert result.time_limited and "after 2 solves" in result.time_limit_detail
    # Both anchors survive; the epsilon point between them was skipped.
    assert len(result.points) == 2 and not result.global_solve_audits
    assert {p.j_ch for p in result.points} == {min(p.j_ch for p in complete.points),
                                               max(p.j_ch for p in complete.points)}


def test_time_limit_is_classified_for_the_run_record():
    """TimeLimitReached becomes failure type wall_time_limit with the planner sentence as summary."""
    from app.workspace.run_failures import build_failure_report

    try:
        raise TimeLimitReached("The run time limit was reached during candidate generation.")
    except TimeLimitReached as exc:
        report = build_failure_report(exc, "optimizing")
    assert report["failure_type"] == "wall_time_limit"
    assert report["summary"] == "The run time limit was reached during candidate generation."


def test_solver_deadline_counts_from_claim_and_keeps_publication_reserve():
    """Deadline = claim time + wall time - reserve, on the monotonic clock."""
    from app.workspace.worker import solver_deadline

    now = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    run = {"budget": {"wall_time_seconds": 3600},
           "started_at": (now - timedelta(seconds=100)).isoformat()}
    deadline = solver_deadline(run, wall_clock=lambda: now.timestamp(), clock=lambda: 50.0)
    assert deadline == pytest.approx(50.0 + 3600 - 360 - 100)


def test_supervisor_gives_publishing_run_the_reserve_as_grace(monkeypatch):
    """Past the wall time a persisting child keeps running within the reserve, then finishes."""
    from app.workspace import worker

    process = SimpleNamespace(returncode=None)
    process.poll = lambda: process.returncode
    run = {"run_id": "job", "status": "running", "budget": {"wall_time_seconds": 100}}
    # Reserve for 100 s is 50 s: at 120 s the persisting child is still allowed.
    clock = iter([0.0, 10.0, 120.0, 130.0])
    states = iter(["persisting", "persisting"])
    finished = []

    def get_run(run_id):
        """Persisting until the child exits, then completed."""
        if process.returncode == 0:
            return {"status": "completed", "results_ready": True, "stage": "completed"}
        return {"status": next(states), "results_ready": False, "stage": "persisting"}

    def patch_run(*args, **kwargs):
        """Heartbeat; the child publishes after the second one."""
        if len(heartbeats) == 1:
            process.returncode = 0
        heartbeats.append(1)

    heartbeats = []
    service = SimpleNamespace(get_run=get_run, patch_run=patch_run,
                              finish_run=lambda *a: finished.append(a))
    monkeypatch.setattr(worker, "claim_next", lambda *_, **kwargs: run)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(worker, "_stop_child", lambda _: None)
    monkeypatch.setattr(worker.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    assert worker.supervise_once(service, "owner") is True
    assert finished == []


def test_run_summary_exposes_partial_result():
    """Run list and status views carry the time-limit flag and detail from the metadata."""
    from app.workspace.run_views import run_summary

    partial = run_summary({"run_id": "r", "status": "completed",
                           "metadata": {"time_limited": True, "time_limit_detail": "2 of 43 SEFIs ..."}})
    assert partial["time_limited"] is True and partial["time_limit_detail"] == "2 of 43 SEFIs ..."
    plain = run_summary({"run_id": "r", "status": "running", "metadata": None})
    assert "time_limited" not in plain and "time_limit_detail" not in plain


def test_coupled_cut_without_rule_feasible_options_raises_time_limit(clock):
    """A binding cap that only the price loop can meet: a cut before it is a time limit, not infeasibility."""
    from test_coupled_frontier import free_small_tank_load

    cap = min(free_small_tank_load()) / 4
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, cap)])
    with pytest.raises(TimeLimitReached, match="plant rules"):
        build_coupled_frontier(pools, members, config, point_count=3, block_option_count=3,
                               per_block_total_seconds=10, block_worker_count=1,
                               large_block_candidate_threshold=1,
                               progress=advance_on(clock, "pricing_models", after=len(BLOCKS)),
                               deadline=clock.now + 3600)


def test_block_reaching_deadline_after_first_anchor_keeps_it_and_caps_tiers(clock, monkeypatch):
    """The coverage anchor is skipped once the deadline passed; tiers get at most the time left."""
    from production_wheel.optimization.block_session import BlockSolverSession

    limits = []
    original_expression = BlockSolverSession._solve_expression
    original_solve = BlockSolverSession.solve

    def capped(self, expression):
        """Record the tier time limit HiGHS receives."""
        result = original_expression(self, expression)
        limits.append(self.solver.config.time_limit)
        return result

    def then_late(self, *args, **kwargs):
        """Solve, then move the clock past the deadline."""
        result = original_solve(self, *args, **kwargs)
        clock.now += 10_000.0
        return result

    monkeypatch.setattr(BlockSolverSession, "_solve_expression", capped)
    monkeypatch.setattr(BlockSolverSession, "solve", then_late)
    pools, members, config = coupled_case([])
    pool = next(p for p in pools if p.block_key == ("P", "S"))
    options, audits, _ = _build_one_greenfield_block_options(
        pool, [m for m in members if m.block_key == pool.block_key], config,
        option_count=5, stage_seconds=10, deadline=clock.now + 3)
    assert [a.request_kind for a in audits] == ["operations_anchor"]
    assert audits[0].refinement_reason == "deadline_reached" and len(options) == 1
    assert limits and all(limit <= 3 for limit in limits)


def test_hard_stop_kills_a_block_that_ignores_the_deadline(monkeypatch):
    """A forked block stuck past deadline + grace is killed; it gets the fallback, its sibling keeps its options."""
    import time

    from production_wheel import parallel_blocks

    real = parallel_blocks._build_one_greenfield_block_options

    def stuck_on_t(pool, members, config, option_count, stage_seconds, deadline=None):
        """Block T never returns in time (like a presolve that ignores the limit)."""
        if pool.block_key == ("P", "T"):
            time.sleep(120)
        return real(pool, members, config, option_count, stage_seconds, deadline)

    monkeypatch.setattr(parallel_blocks, "_build_one_greenfield_block_options", stuck_on_t)
    monkeypatch.setattr(parallel_blocks, "HARD_STOP_GRACE_SECONDS", 0.5)
    pools, members, config = coupled_case([])
    started = time.monotonic()
    execution = parallel_blocks.solve_block_frontiers_parallel(
        pools, members, config, 3, {p.block_key: 10.0 for p in pools}, worker_count=2,
        large_block_candidate_threshold=10**9, deadline=time.monotonic() + 15)
    assert time.monotonic() - started < 60
    sources = {key: {o.source for o in options} for key, options, _, _ in execution.completed}
    assert sources[("P", "T")] == {DEADLINE_FALLBACK_SOURCE}
    assert DEADLINE_FALLBACK_SOURCE not in sources[("P", "S")]
    assert not execution.failures
