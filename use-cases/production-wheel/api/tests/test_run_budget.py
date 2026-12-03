"""Run budget: plant-wide search paths use the time left to the run deadline.

Covers (see ``docs/run-budget.md``):

- the joint path (preferred line, missing singleton cover): under a run
  deadline its solves use the time left until the deadline, spread over the
  requests still to solve; without a deadline they keep sharing
  ``total_seconds`` (unchanged behavior);
- the plant-rule price loop: its budget is the time left until the deadline,
  ``max(300, 5 x per_block_total_seconds)`` without one, and ``coupling_seconds``
  always overrides;
- the non-blocking draft validation warning for plant-wide rules with a wall
  time below 7200 s.

The deadline clock (``production_wheel.deadline._clock``) is replaced by a fake
clock, as in ``test_run_deadline.py``, so the remaining time is exact.

Run with:
    cd api && ../.venv/bin/python -m pytest -q tests/test_run_budget.py
"""

import time

import pytest

from app.workspace.repository import MemoryRepository
from app.workspace.run_budget import PLANT_RULE_RECOMMENDED_WALL_TIME_SECONDS, plant_rule_budget_warning
from app.workspace.service import WorkspaceService
from production_wheel.coupled import frontier as coupled_frontier
from production_wheel.coupled.frontier import build_coupled_frontier, price_loop_seconds
from production_wheel.joint_frontier import JOINT_OBJECTIVE_TIERS, build_joint_frontier, joint_tier_seconds
from production_wheel.optimization.joint_session import JointSolverSession
from test_business_rules import tank_capacity_rule
from test_coupled_frontier import coupled_case
from test_run_deadline import clock  # noqa: F401  (pytest fixture: fake deadline clock)


def record_joint_limits(monkeypatch, fake_clock=None, step_seconds=0.0):
    """Record the tier time limit of every joint solve; optionally advance the clock.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        fake_clock: The fake deadline clock, moved forward after each solve.
        step_seconds: Seconds added to the fake clock after each solve.

    Returns:
        The list that receives each solve's ``time_limit_seconds``.
    """
    limits = []
    original = JointSolverSession.solve

    def recorded(self, mode, **kwargs):
        """Record the limit, solve as usual, then simulate the solve's duration."""
        limits.append(kwargs["time_limit_seconds"])
        result = original(self, mode, **kwargs)
        if fake_clock is not None:
            fake_clock.now += step_seconds
        return result

    monkeypatch.setattr(JointSolverSession, "solve", recorded)
    return limits


def test_joint_tier_seconds_spreads_and_caps():
    """Per tier: the request's share of the remaining time over six tiers, capped."""
    assert joint_tier_seconds(600.0, 5, 1000.0) == pytest.approx(600 / 5 / JOINT_OBJECTIVE_TIERS)
    assert joint_tier_seconds(600.0, 5, 10.0) == 10.0
    # Zero or negative request counts are read as one request.
    assert joint_tier_seconds(60.0, 0, 1000.0) == pytest.approx(10.0)


def test_joint_path_uses_remaining_deadline_time_spread_over_requests(clock, monkeypatch):
    """Under a deadline, total_seconds does not bound the joint solves."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    limits = record_joint_limits(monkeypatch, clock, step_seconds=100.0)
    point_count = 5
    result = build_joint_frontier(pools, members, config, point_count=point_count, total_seconds=60,
                                  deadline=clock.now + 3000)
    assert result.global_solve_audits, "the epsilon schedule must have run"
    cap = config.solver_limits.time_limit_seconds
    schedule = point_count - 2
    expected = [
        # Coverage anchor: 3000 s left, both anchors and the schedule to solve.
        min(cap, 3000 / (2 + schedule) / 6),
        # Operations anchor: one solve (100 s) later, one request fewer.
        min(cap, 2900 / (1 + schedule) / 6),
        # First schedule point: all schedule points still to solve.
        min(cap, 2800 / schedule / 6),
    ]
    assert limits[:3] == pytest.approx(expected)
    # The old budget (total_seconds 60 -> at most 10 s per tier) no longer applies.
    assert all(limit > 60 / 6 for limit in limits[:3])
    # The configured per_block_total_seconds stays in the result metadata.
    assert result.per_block_total_seconds == 60


def test_joint_path_stage_limit_caps_each_tier_under_deadline(clock, monkeypatch):
    """An explicit stage limit still caps every tier, even with plenty of time left."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    limits = record_joint_limits(monkeypatch)
    build_joint_frontier(pools, members, config, point_count=5, stage_seconds=7.0,
                         deadline=clock.now + 3600)
    assert limits and all(limit == 7.0 for limit in limits)


def test_joint_path_without_deadline_keeps_total_seconds(monkeypatch):
    """Without a deadline the first solve may use total_seconds / 6 per tier (as before)."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    limits = record_joint_limits(monkeypatch)
    result = build_joint_frontier(pools, members, config, point_count=5, total_seconds=60)
    assert limits[0] == pytest.approx(60 / 6, rel=0.05)
    assert all(limit <= 10.0 for limit in limits)
    assert not result.time_limited


def test_price_loop_budget_rules(clock):
    """Explicit override, then the deadline, then the per-SEFI-based default."""
    assert price_loop_seconds(None, 120, None) == 600
    assert price_loop_seconds(None, 10, None) == 300
    assert price_loop_seconds(None, None, None) == 300
    assert price_loop_seconds(None, 120, clock.now + 5000) == pytest.approx(5000)
    assert price_loop_seconds(42.0, 120, clock.now + 5000) == 42.0
    assert price_loop_seconds(42.0, 120, None) == 42.0


def record_loop_budget(monkeypatch):
    """Record the seconds the price loop gets (its loop deadline minus now).

    Returns:
        The list that receives one value per ``_generate_columns`` call.
    """
    budgets = []
    original = coupled_frontier._generate_columns

    def recorded(library, kind, config, **kwargs):
        """Record the loop budget, then run the real column generation."""
        budgets.append(kwargs["deadline"] - time.monotonic())
        return original(library, kind, config, **kwargs)

    monkeypatch.setattr(coupled_frontier, "_generate_columns", recorded)
    return budgets


def test_price_loop_gets_time_left_to_deadline(clock, monkeypatch):
    """With a deadline the loop budget is the time left, not 5 x per_block_total_seconds."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    budgets = record_loop_budget(monkeypatch)
    build_coupled_frontier(pools, members, config, point_count=3, block_option_count=3,
                           per_block_total_seconds=10, block_worker_count=1,
                           large_block_candidate_threshold=1, deadline=clock.now + 5000)
    # The fake clock does not move, so 5000 s are left; the real clock only
    # advances by the few seconds the test itself takes.
    assert budgets and budgets[0] > 4900


def test_price_loop_default_without_deadline(monkeypatch):
    """Without a deadline the loop keeps max(300, 5 x per_block_total_seconds)."""
    pools, members, config = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    budgets = record_loop_budget(monkeypatch)
    build_coupled_frontier(pools, members, config, point_count=3, block_option_count=3,
                           per_block_total_seconds=10, block_worker_count=1,
                           large_block_candidate_threshold=1)
    assert budgets and 250 < budgets[0] <= 300


def test_budget_warning_for_plant_wide_rules():
    """Selection bounds or a preferred line with a short wall time get the warning."""
    _, _, bounded = coupled_case([tank_capacity_rule(0, 100, 1e6)])
    warning = plant_rule_budget_warning(bounded, {"wall_time_seconds": 3600})
    assert warning.startswith("This draft has plant-wide rules (1 selection bound(s): small-tank)")
    assert "7200" in warning and "partial result" in warning and "per SEFI" in warning
    # Missing budget fields take the defaults (3600 s).
    assert plant_rule_budget_warning(bounded, None) == warning
    assert plant_rule_budget_warning(bounded, {"wall_time_seconds": PLANT_RULE_RECOMMENDED_WALL_TIME_SECONDS}) is None
    _, _, plain = coupled_case([])
    assert plant_rule_budget_warning(plain, {"wall_time_seconds": 600}) is None
    preferred = plain.model_copy(update={"preferred_line": "L1"})
    assert "preferred line L1" in plant_rule_budget_warning(preferred, {"wall_time_seconds": 600})


def fini_row(material):
    """One modeled fini_master row of plant P, SEFI S (FIXED PV PV1)."""
    return {
        "plant": "P", "material": material, "sefi": "S", "fini_plant_key": f"{material}/P",
        "model_status": "modeled", "exclusion_reason": None,
        "optimized_pv_model_status": "modeled", "optimized_pv_exclusion_reason": None,
        "forecast_litres_12m": 1000, "package_volume": 1, "pallet_litres_resolved": 10,
        "eligible_lines": "L1", "fixed_pv": "PV1",
    }


def test_validate_draft_warns_about_wall_time_for_plant_rules():
    """The Validate panel and the assistant receive the warning; it does not block."""
    service = WorkspaceService(MemoryRepository())
    source = service.register_dataset(
        "budget",
        {"metadata": {"plant": "P", "settings": {}}, "issues": [],
         "tables": {"fini_master": [fini_row("001"), fini_row("002")],
                    "production_versions": [{"plant": "P", "sefi": "S", "production_version": "PV1",
                                             "lot_size_litres": 100, "active": True}]}},
        [],
    )
    service.publish_dataset(source["dataset_id"])
    draft = service.create_draft(source["dataset_id"])
    validation = service.validate_draft(draft["draft_id"])
    assert validation["valid"], validation
    assert not any("plant-wide rules" in warning for warning in validation["warnings"])

    bounded = service.update_draft(draft["draft_id"], draft["revision"],
                                   {"request": {"constraints": [tank_capacity_rule(0, 100, 1e6)]}})
    validation = service.validate_draft(bounded["draft_id"])
    assert validation["valid"], validation
    assert any(warning.startswith("This draft has plant-wide rules") for warning in validation["warnings"])

    longer = service.update_draft(bounded["draft_id"], bounded["revision"], {"budget": {"wall_time_seconds": 7200}})
    validation = service.validate_draft(longer["draft_id"])
    assert validation["valid"], validation
    assert not any("plant-wide rules" in warning for warning in validation["warnings"])
