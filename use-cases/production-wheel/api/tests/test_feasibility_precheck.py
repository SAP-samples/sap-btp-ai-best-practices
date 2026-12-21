"""Tests for the <1s aggregate LP feasibility pre-check, draft gate, and AI assistant integration."""

from __future__ import annotations

from pathlib import Path

from app.agent.tools.workspace_tools import workspace_tools
from app.workspace.repository import MemoryRepository
from app.workspace.service import WorkspaceService
from production_wheel.candidates import CandidateMember, ProductionVersion
from production_wheel.precheck import precheck_rules
from production_wheel.scenarios import CanonicalInputs
from production_wheel.schemas import RunConfig


def _tank_measure(lo: float, hi: float) -> dict:
    """Standard tank-bucket lots/day measure: if(lo < pv_lot_litres <= hi, batches_per_day, 0)."""
    return {
        "op": "if",
        "args": [
            {
                "op": "and",
                "args": [
                    {"op": "gt", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": lo}]},
                    {"op": "lte", "args": [{"op": "field", "field": "group.pv_lot_litres"}, {"op": "literal", "value": hi}]},
                ],
            },
            {"op": "field", "field": "group.batches_per_day"},
            {"op": "literal", "value": 0},
        ],
    }


def _tank_cap(cid: str, lo: float, hi: float, upper: float, plant: str = "PL02") -> dict:
    return {
        "kind": "selection_bound",
        "constraint_id": cid,
        "scope": {"plant": plant},
        "approval_status": "approved",
        "description": f"Tank ({lo}, {hi}] <= {upper} lots/day",
        "source_text": f"Tank ({lo}, {hi}] <= {upper} lots/day",
        "measure": _tank_measure(lo, hi),
        "upper": upper,
    }


def _pairwise_balance(cid: str, lo_a: float, hi_a: float, cap_a: float,
                      lo_b: float, hi_b: float, cap_b: float, spread: float = 0.10,
                      plant: str = "PL02") -> dict:
    """Pairwise selection_bound: -spread <= L_a/C_a - L_b/C_b <= spread."""
    util_a = {"op": "div", "args": [_tank_measure(lo_a, hi_a), {"op": "literal", "value": cap_a}]}
    util_b = {"op": "div", "args": [_tank_measure(lo_b, hi_b), {"op": "literal", "value": cap_b}]}
    return {
        "kind": "selection_bound",
        "constraint_id": cid,
        "scope": {"plant": plant},
        "approval_status": "approved",
        "description": f"Balance {cid} within +/-{int(spread * 100)}pp",
        "source_text": f"Balance {cid} within +/-{int(spread * 100)}pp",
        "measure": {"op": "sub", "args": [util_a, util_b]},
        "lower": -spread,
        "upper": spread,
    }


def _pl02_like_inputs() -> CanonicalInputs:
    """PL02-shaped 3-tank portfolio where the 15,000 L tank can reach at most ~44% utilization.

    demand_days = 100, canonical_factor = 0.9:
    - S1, S2, S3 (main SEFIs, 1000 L & 5000 L PVs): total daily demand = 9,000 L/day.
    - S4 (only 15kL-eligible SEFI, 5000 L & 15000 L PVs): daily demand = 12,000 L/day.
      At 15,000 L (eff = 13,500 L), max load = 12,000 / 13,500 = 0.8889 lots/day on cap 2.0 => 44.4% max!
    - Tank caps: small (<=1000 L, cap 10), mid (<=5000 L, cap 3), large (<=15000 L, cap 2).
    """
    members = (
        CandidateMember("F1", "PL02", "S1", frozenset({"L1"}), 300_000.0, 500.0, 1.0, fixed_pv="PV1", fixed_lot_litres=1000.0),
        CandidateMember("F2", "PL02", "S1", frozenset({"L1"}), 150_000.0, 500.0, 1.0, fixed_pv="PV1", fixed_lot_litres=1000.0),
        CandidateMember("F3", "PL02", "S2", frozenset({"L1"}), 300_000.0, 500.0, 2.5, fixed_pv="PV1", fixed_lot_litres=1000.0),
        CandidateMember("F4", "PL02", "S2", frozenset({"L1"}), 150_000.0, 500.0, 2.5, fixed_pv="PV1", fixed_lot_litres=1000.0),
        CandidateMember("F5", "PL02", "S3", frozenset({"L1"}), 540_000.0, 500.0, 5.0, fixed_pv="PV2", fixed_lot_litres=5000.0),
        CandidateMember("F6", "PL02", "S3", frozenset({"L1"}), 360_000.0, 500.0, 5.0, fixed_pv="PV2", fixed_lot_litres=5000.0),
        CandidateMember("F7", "PL02", "S4", frozenset({"L1"}), 700_000.0, 500.0, 5.0, fixed_pv="PV2", fixed_lot_litres=5000.0),
        CandidateMember("F8", "PL02", "S4", frozenset({"L1"}), 500_000.0, 500.0, 5.0, fixed_pv="PV2", fixed_lot_litres=5000.0),
    )
    versions = (
        ProductionVersion("PL02", "S1", "PV1", 1000.0),
        ProductionVersion("PL02", "S1", "PV2", 5000.0),
        ProductionVersion("PL02", "S2", "PV1", 1000.0),
        ProductionVersion("PL02", "S2", "PV2", 5000.0),
        ProductionVersion("PL02", "S3", "PV1", 1000.0),
        ProductionVersion("PL02", "S3", "PV2", 5000.0),
        ProductionVersion("PL02", "S4", "PV2", 5000.0),
        ProductionVersion("PL02", "S4", "PV3", 15000.0),
    )
    return CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)


def test_precheck_detects_infeasible_pairwise_tank_balance_in_under_1s():
    """All-tank +/-10pp pairwise balance is caught as blocking infeasible with accurate 15kL ceiling."""
    inputs = _pl02_like_inputs()
    rules = [
        _tank_cap("SMALL_CAP", 0, 1000, 10.0),
        _tank_cap("MID_CAP", 1000, 5000, 3.0),
        _tank_cap("LARGE_CAP", 5000, 15000, 2.0),
        _pairwise_balance("BAL_SM", 0, 1000, 10.0, 1000, 5000, 3.0, 0.10),
        _pairwise_balance("BAL_SL", 0, 1000, 10.0, 5000, 15000, 2.0, 0.10),
        _pairwise_balance("BAL_ML", 1000, 5000, 3.0, 5000, 15000, 2.0, 0.10),
    ]
    config = RunConfig.model_validate({
        "coverage_mode": "PARETO",
        "pv_mode": "OPTIMIZED",
        "matrix_mode": "OFF",
        "demand_days": 100,
        "productive_weeks": 20,
        "canonical_factor": 0.9,
        "business_rules": rules,
    })
    res = precheck_rules(inputs, config)
    assert res["applicable"] is True
    assert res["elapsed_seconds"] < 1.0
    assert res["status"] == "infeasible"
    assert res["blocking"] is True
    assert res["errors"]
    large = next(b for b in res["buckets"] if b["rule_id"] == "LARGE_CAP")
    assert large["eligible_sefi_count"] == 1
    assert 43.0 <= large["max_utilization_pct"] <= 46.0
    assert res["min_achievable_spread_pct"] > 20.0
    assert res["min_achievable_peak_pct"] < 85.0


def test_precheck_accepts_uniform_85pct_caps_and_skips_group_count_rules():
    """Uniform 85% caps pass as feasible; non-demand-linear group count rules are safely skipped."""
    inputs = _pl02_like_inputs()
    rules = [
        _tank_cap("SMALL_CAP", 0, 1000, 8.5),
        _tank_cap("MID_CAP", 1000, 5000, 2.55),
        _tank_cap("LARGE_CAP", 5000, 15000, 1.7),
        {
            "kind": "selection_bound",
            "constraint_id": "GROUP_COUNT",
            "scope": {"plant": "PL02"},
            "approval_status": "approved",
            "measure": {"op": "literal", "value": 1},
            "upper": 5,
        },
    ]
    config = RunConfig.model_validate({
        "coverage_mode": "PARETO",
        "pv_mode": "OPTIMIZED",
        "matrix_mode": "OFF",
        "demand_days": 100,
        "productive_weeks": 20,
        "canonical_factor": 0.9,
        "business_rules": rules,
    })
    res = precheck_rules(inputs, config)
    assert res["status"] == "feasible"
    assert res["blocking"] is False
    assert "GROUP_COUNT" in res["non_decomposable_rules"]


def test_precheck_borderline_within_rounding_margin_warns_without_blocking():
    """A 3% violation falls inside the 5% rounding margin and warns instead of blocking."""
    inputs = _pl02_like_inputs()
    # Physical minimum load on small+mid+large requires min peak ~73.5% on caps (10, 3, 2).
    # Give a single total-demand upper cap ~3% below minimum possible batches/day across all PVs.
    # Min batches/day = S1(4500/4500=1) + S2(4500/4500=1) + S3(9000/4500=2) + S4(12000/13500=0.8889) = 4.8889.
    cap = 4.8889 * 0.97  # ~3% below LP minimum -> within 5% margin!
    config = RunConfig.model_validate({
        "coverage_mode": "PARETO",
        "pv_mode": "OPTIMIZED",
        "matrix_mode": "OFF",
        "demand_days": 100,
        "productive_weeks": 20,
        "canonical_factor": 0.9,
        "business_rules": [_tank_cap("ALL_TANKS_TIGHT", 0, 20000, cap)],
    })
    res = precheck_rules(inputs, config)
    assert res["status"] == "borderline"
    assert res["blocking"] is False
    assert any("borderline" in w.lower() for w in res["warnings"])


def test_validate_draft_and_assistant_block_infeasible_proposals():
    """validate_draft blocks launch and propose_profile_constraints blocks infeasible cards."""
    service = WorkspaceService(MemoryRepository())
    inputs = _pl02_like_inputs()
    fini_rows = [
        {
            "material": m.fini_id,
            "plant": m.plant,
            "sefi": m.sefi,
            "eligible_lines": "L1",
            "forecast_litres_12m": m.demand_litres,
            "pallet_litres_resolved": m.pallet_litres,
            "package_volume": m.package_volume,
            "fixed_pv": m.fixed_pv,
            "lot_size_considered_litres": m.fixed_lot_litres,
            "pck_code": "PCK1",
            "model_status": "modeled",
            "optimized_pv_model_status": "modeled",
            "source_horizon_days": 100,
        }
        for m in inputs.members
    ]
    pv_rows = [
        {"plant": v.plant, "sefi": v.sefi, "production_version": v.pv_id, "lot_size_litres": v.nominal_lot_litres, "active": 1}
        for v in inputs.production_versions
    ]
    ds = service.register_dataset(
        "PL02-test",
        {
            "tables": {"fini_master": fini_rows, "production_versions": pv_rows, "production_version_masses": []},
            "metadata": {"plant": "PL02", "settings": {"demand_days": 100, "productive_weeks": 20, "canonical_factor": 0.9}},
            "issues": [],
        },
        [],
    )
    service.publish_dataset(ds["dataset_id"])
    defaults = service.plant_profile_defaults()
    profile = service.create_plant_profile({"name": "PL02 Test", "plant": "PL02", **defaults})

    # 1. Agent tools: check_rule_feasibility + propose_profile_constraints gate.
    events = []
    tools = {t.name: t for t in workspace_tools(service, "ctx-precheck", on_event=events.append)}
    service.context("ctx-precheck", {"dataset_id": ds["dataset_id"], "plant_profile_id": profile["profile_id"]})

    bad_rules = [
        _tank_cap("SMALL_CAP", 0, 1000, 10.0),
        _tank_cap("MID_CAP", 1000, 5000, 3.0),
        _tank_cap("LARGE_CAP", 5000, 15000, 2.0),
        _pairwise_balance("BAL_SM", 0, 1000, 10.0, 1000, 5000, 3.0, 0.10),
        _pairwise_balance("BAL_SL", 0, 1000, 10.0, 5000, 15000, 2.0, 0.10),
        _pairwise_balance("BAL_ML", 1000, 5000, 3.0, 5000, 15000, 2.0, 0.10),
    ]
    check = tools["check_rule_feasibility"].invoke({"rules": bad_rules})
    assert check["status"] == "infeasible" and check["blocking"] is True

    blocked = tools["propose_profile_constraints"].invoke({
        "changes": [{"action": "add_constraint", "constraint": r} for r in bad_rules],
        "summary": "Add 3 tank caps and 3 pairwise balance rules",
    })
    assert blocked["status"] == "infeasible_proposal_blocked"
    assert not any(e.get("type") == "profile_proposal" for e in events)

    # 2. Feasible 85% caps pass proposal gate and emit an approval card.
    good_rules = [
        _tank_cap("SMALL_CAP", 0, 1000, 8.5),
        _tank_cap("MID_CAP", 1000, 5000, 2.55),
        _tank_cap("LARGE_CAP", 5000, 15000, 1.7),
    ]
    ok = tools["propose_profile_constraints"].invoke({
        "changes": [{"action": "add_constraint", "constraint": r} for r in good_rules],
        "summary": "Add 3 tank caps at 85%",
    })
    assert ok["status"] == "awaiting_user_approval"
    assert ok["feasibility_precheck"]["status"] == "feasible"
    assert any(e.get("type") == "profile_proposal" for e in events)

    # 3. Draft validation hard-blocks infeasible rules directly on a draft.
    draft = service.create_draft(ds["dataset_id"], profile["profile_id"], "Infeasible test")
    draft = service.update_draft(draft["draft_id"], draft["revision"], {"request": {"constraints": bad_rules}})
    validation = service.validate_draft(draft["draft_id"])
    assert validation["valid"] is False
    assert validation["feasibility_precheck"]["blocking"] is True
    assert validation["errors"]


def test_plant_settings_sweeps_all_published_datasets_of_plant():
    """Without a selected dataset (Plant Settings), check_rule_feasibility and proposals sweep all plant datasets."""
    service = WorkspaceService(MemoryRepository())
    inputs = _pl02_like_inputs()

    def _register(name: str, plant: str, demand_scale: float = 1.0, horizon: int = 100, publish: bool = True):
        fini_rows = [
            {
                "material": m.fini_id,
                "plant": plant,
                "sefi": m.sefi,
                "eligible_lines": "L1",
                "forecast_litres_12m": m.demand_litres * demand_scale,
                "pallet_litres_resolved": m.pallet_litres,
                "package_volume": m.package_volume,
                "fixed_pv": m.fixed_pv,
                "lot_size_considered_litres": m.fixed_lot_litres,
                "pck_code": "PCK1",
                "model_status": "modeled",
                "optimized_pv_model_status": "modeled",
                "source_horizon_days": horizon,
            }
            for m in inputs.members
        ]
        pv_rows = [
            {"plant": plant, "sefi": v.sefi, "production_version": v.pv_id, "lot_size_litres": v.nominal_lot_litres, "active": 1}
            for v in inputs.production_versions
        ]
        ds = service.register_dataset(
            name,
            {
                "tables": {"fini_master": fini_rows, "production_versions": pv_rows, "production_version_masses": []},
                "metadata": {"plant": plant, "settings": {"demand_days": horizon, "productive_weeks": 20, "canonical_factor": 0.9}},
                "issues": [],
            },
            [],
        )
        if publish:
            service.publish_dataset(ds["dataset_id"])
        return ds

    ds_base = _register("PL02-Base", "PL02", demand_scale=1.0, horizon=100, publish=True)
    ds_surge = _register("PL02-Surge", "PL02", demand_scale=1.6, horizon=100, publish=True)
    _register("PL02-Draft-Unpublished", "PL02", demand_scale=5.0, horizon=100, publish=False)
    _register("PL02-Annual", "PL02", demand_scale=1.0, horizon=250, publish=True)
    _register("PL01-OtherPlant", "PL01", demand_scale=5.0, horizon=100, publish=True)

    defaults = service.plant_profile_defaults()
    profile = service.create_plant_profile({"name": "PL02 Settings Profile", "plant": "PL02", **defaults})

    events = []
    tools = {t.name: t for t in workspace_tools(service, "ctx-settings", on_event=events.append)}
    # Simulate Plant Settings page: ONLY plant_profile_id in context, NO dataset_id!
    service.context("ctx-settings", {"plant_profile_id": profile["profile_id"]})

    # 1. Impossible across ALL published PL02 datasets -> blocked even with no dataset_id in context!
    bad_rules = [
        _tank_cap("SMALL_CAP", 0, 1000, 10.0),
        _tank_cap("MID_CAP", 1000, 5000, 3.0),
        _tank_cap("LARGE_CAP", 5000, 15000, 2.0),
        _pairwise_balance("BAL_SM", 0, 1000, 10.0, 1000, 5000, 3.0, 0.10),
        _pairwise_balance("BAL_SL", 0, 1000, 10.0, 5000, 15000, 2.0, 0.10),
        _pairwise_balance("BAL_ML", 1000, 5000, 3.0, 5000, 15000, 2.0, 0.10),
    ]
    res_bad = tools["check_rule_feasibility"].invoke({"rules": bad_rules})
    assert res_bad["scope"] == "plant_datasets"
    assert res_bad["dataset_count"] == 3  # Base, Surge, Annual (PL01 and unpublished excluded!)
    assert res_bad["evaluated_count"] == 3
    assert res_bad["skipped_count"] == 0
    assert res_bad["infeasible_count"] == 3
    assert res_bad["status"] == "infeasible"
    assert res_bad["blocking"] is True

    blocked = tools["propose_profile_constraints"].invoke({
        "changes": [{"action": "add_constraint", "constraint": r} for r in bad_rules],
        "summary": "Pairwise +/-10pp balance across PL02",
    })
    assert blocked["status"] == "infeasible_proposal_blocked"
    assert not events

    # 2. Feasible on PL02-Base (85% caps) and PL02-Annual (250d) but infeasible on PL02-Surge (+60% demand) -> partial warning, card allowed!
    caps_85 = [
        _tank_cap("SMALL_CAP", 0, 1000, 8.5),
        _tank_cap("MID_CAP", 1000, 5000, 2.55),
        _tank_cap("LARGE_CAP", 5000, 15000, 1.7),
    ]
    res_partial = tools["check_rule_feasibility"].invoke({"rules": caps_85})
    assert res_partial["status"] == "partial"
    assert res_partial["blocking"] is False
    assert res_partial["feasible_count"] == 2
    assert res_partial["infeasible_count"] == 1
    assert any("PL02-Surge" in w for w in res_partial["warnings"])

    proposal_res = tools["propose_profile_constraints"].invoke({
        "changes": [{"action": "add_constraint", "constraint": r} for r in caps_85],
        "summary": "85% caps across PL02",
    })
    assert proposal_res["status"] == "awaiting_user_approval"
    assert proposal_res["feasibility_precheck"]["status"] == "partial"
    card = next(e for e in events if e.get("type") == "profile_proposal")
    assert card["feasibility_summary"]["status"] == "partial"
    assert len(card["feasibility_summary"]["datasets"]) == 3

    # 3. If PL02-Surge IS explicitly selected in context, proposing caps_85 is now BLOCKED!
    service.context("ctx-settings", {"dataset_id": ds_surge["dataset_id"]})
    blocked_selected = tools["propose_profile_constraints"].invoke({
        "changes": [{"action": "add_constraint", "constraint": r} for r in caps_85],
        "summary": "85% caps while viewing Surge dataset",
    })
    assert blocked_selected["status"] == "infeasible_proposal_blocked"
    assert blocked_selected["feasibility_precheck"]["blocking"] is True

    # 4. If PL02-Base IS selected, proposing caps_85 succeeds with partial warning for PL02-Surge.
    service.context("ctx-settings", {"dataset_id": ds_base["dataset_id"]})
    ok_selected = tools["propose_profile_constraints"].invoke({
        "changes": [{"action": "add_constraint", "constraint": r} for r in caps_85],
        "summary": "85% caps while viewing Base dataset",
    })
    assert ok_selected["status"] == "awaiting_user_approval"
    assert ok_selected["feasibility_precheck"]["status"] == "partial"


def test_precheck_discrete_singleton_milp_catches_fractional_lp_gap():
    """A 1-FINI SEFI cannot split fractionally between two tank buckets; discrete MILP blocks it."""
    # Single 1-FINI SEFI S1: demand_days=100, canonical_factor=1.0, demand=10000 -> daily=100 L/day.
    # PV1=500 L -> raw_roc=5 -> R=5 -> 0.20 lots/day (in small tank <=1000).
    # PV2=2000 L -> raw_roc=20 -> R=20 -> 0.05 lots/day (in big tank 1000-5000).
    # Caps: small <= 0.12, big <= 0.03.
    # Continuous LP can pick x_PV1=0.5 (0.10 <= 0.12) and x_PV2=0.5 (0.025 <= 0.03) -> feasible!
    # Discrete 1-FINI MILP must pick PV1 (0.20 > 0.12) OR PV2 (0.05 > 0.03) -> INFEASIBLE!
    members = (
        CandidateMember("F1", "PL02", "S1", frozenset({"L1"}), 10_000.0, 100.0, 1.0, fixed_pv="PV1", fixed_lot_litres=500.0),
    )
    versions = (
        ProductionVersion("PL02", "S1", "PV1", 500.0),
        ProductionVersion("PL02", "S1", "PV2", 2000.0),
    )
    inputs = CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)
    config = RunConfig.model_validate({
        "coverage_mode": "PARETO",
        "pv_mode": "OPTIMIZED",
        "matrix_mode": "OFF",
        "demand_days": 100,
        "productive_weeks": 20,
        "canonical_factor": 1.0,
        "business_rules": [
            _tank_cap("SMALL", 0, 1000, 0.12),
            _tank_cap("BIG", 1000, 5000, 0.03),
        ],
    })
    res = precheck_rules(inputs, config)
    assert res["status"] == "infeasible"
    assert res["blocking"] is True
    assert any("discrete" in e.lower() for e in res["errors"])


def test_precheck_tank_bucket_coverage_gap_and_unverified_status():
    """Active PVs outside all tank buckets emit a coverage warning; non-decomposable-only rules yield 'unverified'."""
    members = (
        CandidateMember("F1", "PL02", "S1", frozenset({"L1"}), 10_000.0, 100.0, 1.0, fixed_pv="PV1", fixed_lot_litres=500.0),
    )
    versions = (
        ProductionVersion("PL02", "S1", "PV1", 500.0),
        ProductionVersion("PL02", "S1", "PV2", 16000.0),  # Outside (0, 15000]!
    )
    inputs = CanonicalInputs(Path("."), (), members, versions, optimized_pv_members=members)
    cfg_gap = RunConfig.model_validate({
        "coverage_mode": "PARETO",
        "pv_mode": "OPTIMIZED",
        "matrix_mode": "OFF",
        "demand_days": 100,
        "productive_weeks": 20,
        "canonical_factor": 1.0,
        "business_rules": [
            _tank_cap("SMALL", 0, 1000, 10.0),
            _tank_cap("BIG", 1000, 15000, 5.0),
        ],
    })
    res_gap = precheck_rules(inputs, cfg_gap)
    assert res_gap["uncovered_tank_pvs"] == [{"pv_lot_litres": 16000.0, "sefi_count": 1}]
    assert any("coverage gap" in w.lower() for w in res_gap["warnings"])

    cfg_unver = RunConfig.model_validate({
        "coverage_mode": "PARETO",
        "pv_mode": "OPTIMIZED",
        "matrix_mode": "OFF",
        "demand_days": 100,
        "productive_weeks": 20,
        "canonical_factor": 1.0,
        "business_rules": [{
            "kind": "selection_bound",
            "constraint_id": "GROUP_COUNT",
            "scope": {"plant": "PL02"},
            "approval_status": "approved",
            "measure": {"op": "literal", "value": 1},
            "upper": 5,
        }],
    })
    res_unver = precheck_rules(inputs, cfg_unver)
    assert res_unver["status"] == "unverified"
    assert res_unver["fully_verified"] is False
    assert res_unver["blocking"] is False
    assert "GROUP_COUNT" in res_unver["non_decomposable_rules"]
