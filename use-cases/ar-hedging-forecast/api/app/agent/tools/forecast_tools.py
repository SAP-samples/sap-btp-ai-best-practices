"""Read-only forecast investigation tools (shared by AI guidance and the chat assistant).

Each tool performs deterministic financial and statistical checks over live
``ARCF_*`` tables so the agent verifies bias direction, recent 3-month trends,
band coverage, payer concentration, sales-plan freshness, and BP override
coherence autonomously before presenting findings and human decisions.

Company-code scope: the model chooses the ``company_code`` argument, so every
tool validates it with ``app.authz.scoped_tool_company_code``. When a Business
Partner runs the agent, codes outside their scope return an error payload and
a missing code defaults to the BP's own company code (never "any company").

Role scope: each tool is wrapped in ``role_tool(...)`` (see ``common.py``).
``inspect_sales_plan_and_bank_evidence`` is limited to Hedge Managers and
Auditors; its sales-org rows are filtered by company code.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from ...authz import current_agent_caller, scoped_tool_company_code
from ...db import repository as repo
from ...services.alerts_service import build_risk_alerts
from ...services.cycle_state import is_cycle_open
from ...services.metrics_service import compare_forecasts, compute_accuracy_summary, verdict_ai_vs_bp
from ...services.monitoring_service import build_drilldown_payload, build_monitoring_payload
from .common import OVERSIGHT, READ_ALL, json_out, role_tool, round_or_none


def _closed_history_for_currency(
    cycle: str,
    currency: str,
    is_active_open: bool,
    company_code: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return closed historical H=1 rows for a currency without leaking open future actuals.

    Args:
        cycle: Active forecast cycle.
        currency: Document currency.
        is_active_open: True when the active cycle is still open.
        company_code: Company code of the run being analysed.

    Returns:
        Lines oldest cycle first, without the older month-end model.
    """
    all_h1 = repo.get_all_latest_h1_lines(company_code)
    ccy = currency.upper()
    rows = [
        r
        for r in all_h1
        if r["currency"] == ccy
        and r.get("actual_febep_dc") is not None
        and not (is_active_open and r["origin_cycle"] >= cycle)
        and not r["is_month_end_model"]
    ]
    rows.sort(key=lambda r: r["origin_cycle"])
    return rows


@tool
@role_tool(READ_ALL)
def get_currency_forecast_snapshot(
    cycle: str,
    currency: str,
    company_code: Optional[str] = None,
) -> str:
    """Return the active AI forecast snapshot, 4 source components, uncertainty variance drivers, forward horizons, and portfolio materiality for one currency and cycle."""
    company_code = scoped_tool_company_code(company_code)
    run = repo.get_latest_run(cycle, company_code)
    if not run:
        return json_out({"error": f"Forecast cycle '{cycle}' not found"})

    ccy = currency.upper()
    all_lines = repo.get_forecast_lines(run["run_id"])
    h1_all = [ln for ln in all_lines if int(ln["horizon"]) == 1]
    ccy_lines = [ln for ln in all_lines if ln["currency"] == ccy]
    if not ccy_lines:
        return json_out({"error": f"Currency '{ccy}' not found in cycle '{cycle}'"})

    h1 = next((ln for ln in ccy_lines if int(ln["horizon"]) == 1), ccy_lines[0])
    total_fx_eur = sum(float(ln["ai_total_eur"]) for ln in h1_all if ln["is_hedged_fx"])
    ai_dc = float(h1["ai_total_dc"])
    ai_eur = float(h1["ai_total_eur"])
    hw80 = h1.get("half_width_80_dc")
    rel_half_width_pct = round((float(hw80) / ai_dc) * 100.0, 1) if (hw80 is not None and ai_dc > 1.0) else None
    p33 = h1.get("p33_dc")
    p33_discount_pct = (
        round(((float(p33) - ai_dc) / ai_dc) * 100.0, 1)
        if (p33 is not None and ai_dc > 1.0)
        else None
    )

    denom = ai_dc if abs(ai_dc) > 1e-6 else 1.0
    components = [
        {
            "source": "Open Invoices",
            "amount_dc": round(float(h1["ai_open_invoices"]), 2),
            "share_pct": round((float(h1["ai_open_invoices"]) / denom) * 100.0, 1),
        },
        {
            "source": "Open Sales Orders",
            "amount_dc": round(float(h1["ai_open_orders"]), 2),
            "share_pct": round((float(h1["ai_open_orders"]) / denom) * 100.0, 1),
        },
        {
            "source": "Sales Plan / Unordered Demand",
            "amount_dc": round(float(h1["ai_sales_plan"]), 2),
            "share_pct": round((float(h1["ai_sales_plan"]) / denom) * 100.0, 1),
        },
        {
            "source": "Unlinked Cash Receipts",
            "amount_dc": round(float(h1["ai_unlinked_cash"]), 2),
            "share_pct": round((float(h1["ai_unlinked_cash"]) / denom) * 100.0, 1),
        },
    ]
    committed_share_pct = round(components[0]["share_pct"] + components[1]["share_pct"], 1)

    variance_drivers = sorted(
        [
            {"driver": "Open Invoices Timing", "share_pct": round((h1.get("share_var_a") or 0.0) * 100.0, 1)},
            {"driver": "Invoice-to-Cash Timing", "share_pct": round((h1.get("share_var_f_rate") or 0.0) * 100.0, 1)},
            {"driver": "Open Sales Orders Volume", "share_pct": round((h1.get("share_var_f_vol_b") or 0.0) * 100.0, 1)},
            {"driver": "Sales Plan Volume", "share_pct": round((h1.get("share_var_f_vol_c") or 0.0) * 100.0, 1)},
            {"driver": "Unlinked Cash Receipts", "share_pct": round((h1.get("share_var_u") or 0.0) * 100.0, 1)},
        ],
        key=lambda d: d["share_pct"],
        reverse=True,
    )
    timing_variance_share_pct = round(
        ((h1.get("share_var_a") or 0.0) + (h1.get("share_var_f_rate") or 0.0)) * 100.0, 1
    )

    horizons = [
        {
            "horizon_months_ahead": int(ln["horizon"]),
            "target_month": ln["target_month"],
            "ai_total_dc": round(float(ln["ai_total_dc"]), 2),
            "p10_dc": round(float(ln["p10_dc"]), 2) if ln.get("p10_dc") is not None else None,
            "p90_dc": round(float(ln["p90_dc"]), 2) if ln.get("p90_dc") is not None else None,
            "confidence_tier": ln["confidence_tier"],
        }
        for ln in sorted(ccy_lines, key=lambda x: int(x["horizon"]))
    ]

    fx_share_pct = (
        round((ai_eur / total_fx_eur) * 100.0, 1)
        if (bool(h1["is_hedged_fx"]) and total_fx_eur > 0)
        else None
    )

    return json_out(
        {
            "cycle": cycle,
            "company_code": run["company_code"],
            "cutoff_date": run["cutoff_date"],
            "target_month": h1["target_month"],
            "currency": ccy,
            "is_hedged_fx": bool(h1["is_hedged_fx"]),
            "portfolio_hedged_fx_share_pct": fx_share_pct,
            "portfolio_hedged_fx_total_eur": round(total_fx_eur, 2),
            "ai_total_dc": round(ai_dc, 2),
            "ai_total_eur": round(ai_eur, 2),
            "fx_rate_to_eur": h1["fx_rate_to_eur"],
            "p10_dc": round(float(h1["p10_dc"]), 2) if h1.get("p10_dc") is not None else None,
            "p33_dc": round(float(p33), 2) if p33 is not None else None,
            "p33_vs_central_pct": p33_discount_pct,
            "p50_dc": round(float(h1["p50_dc"]), 2) if h1.get("p50_dc") is not None else None,
            "p90_dc": round(float(h1["p90_dc"]), 2) if h1.get("p90_dc") is not None else None,
            "half_width_80_pct": rel_half_width_pct,
            "confidence_tier": h1["confidence_tier"],
            "confidence_reason": h1["confidence_reason"],
            "plan_role": run.get("plan_role"),
            "plan_snapshot_date": run.get("plan_snapshot_date"),
            "variant": run.get("variant"),
            "band_method": run.get("band_method"),
            "committed_sources_share_pct": committed_share_pct,
            "components": components,
            "timing_variance_share_pct": timing_variance_share_pct,
            "variance_drivers": variance_drivers,
            "horizons": horizons,
        }
    )


@tool
@role_tool(READ_ALL)
def analyze_currency_accuracy_history(
    cycle: str,
    currency: str,
    company_code: Optional[str] = None,
) -> str:
    """Analyze closed historical accuracy for one currency: overall WAPE, bias direction (over- vs under-forecast), recent 3-month trend vs earlier months, P10-P90 empirical band coverage, worst outlier months, and comparison vs the legacy baseline (pre-AI process)."""
    company_code = scoped_tool_company_code(company_code)
    run = repo.get_latest_run(cycle, company_code)
    if not run:
        return json_out({"error": f"Forecast cycle '{cycle}' not found"})

    ccy = currency.upper()
    sub = repo.get_current_submission(cycle, run["company_code"])
    is_open = is_cycle_open(run, sub)
    hist = _closed_history_for_currency(cycle, ccy, is_open, run["company_code"])
    if not hist:
        return json_out({"currency": ccy, "closed_months": 0, "note": "No closed historical actuals available."})

    # Same figures as the screens: AI and legacy baseline over the months that have both.
    overall_ai, overall_fbl = compare_forecasts(
        {"month": r["target_month"], "actual": r["actual_febep_dc"], "ai": r["ai_total_dc"], "other": r.get("fbl5n_baseline_dc")}
        for r in hist
    )
    has_baseline = overall_fbl["matched_months"] > 0

    bias_pct = overall_ai.get("bias_pct") or 0.0
    if bias_pct >= 4.0:
        bias_direction = "OVER_FORECAST_BIAS"
    elif bias_pct <= -4.0:
        bias_direction = "UNDER_FORECAST_BIAS"
    else:
        bias_direction = "NEUTRAL_BIAS"

    # Recent 3 closed months vs earlier months
    recent_slice = hist[-3:]
    earlier_slice = hist[:-3]
    recent_ai = compute_accuracy_summary(
        [(r["actual_febep_dc"], r["ai_total_dc"]) for r in recent_slice]
    )
    earlier_ai = compute_accuracy_summary(
        [(r["actual_febep_dc"], r["ai_total_dc"]) for r in earlier_slice]
    )

    # Also compute recent full-data cycles (excluding AI-only month if orders/unlinked were absent)
    recent_full = [r for r in hist if r.get("fbl5n_baseline_dc") is not None or r["currency"] == "EUR"][-3:]
    recent_full_ai = compute_accuracy_summary(
        [(r["actual_febep_dc"], r["ai_total_dc"]) for r in recent_full]
    )

    trend_signal = "STABLE"
    if (
        recent_ai.get("wape_pct") is not None
        and earlier_ai.get("wape_pct") is not None
    ):
        diff = recent_ai["wape_pct"] - earlier_ai["wape_pct"]
        if diff <= -5.0:
            trend_signal = "IMPROVING"
        elif diff >= 5.0:
            trend_signal = "DETERIORATING"
        else:
            trend_signal = "PERSISTENT"

    monthly_rows = []
    band_hits = 0
    band_total = 0
    months_under_10pct = 0
    for r in hist:
        act = float(r["actual_febep_dc"])
        ai = float(r["ai_total_dc"])
        err_pct = round(((ai - act) / act) * 100.0, 1) if act > 0 else None
        if err_pct is not None and err_pct < -10.0:
            months_under_10pct += 1
        p10 = r.get("p10_dc")
        p90 = r.get("p90_dc")
        in_band = None
        if p10 is not None and p90 is not None:
            band_total += 1
            in_band = float(p10) <= act <= float(p90)
            if in_band:
                band_hits += 1
        fbl = r.get("fbl5n_baseline_dc")
        fbl_err_pct = (
            round(((float(fbl) - act) / act) * 100.0, 1)
            if (fbl is not None and act > 0)
            else None
        )
        monthly_rows.append(
            {
                "origin_cycle": r["origin_cycle"],
                "target_month": r["target_month"],
                "ai_dc": round(ai, 2),
                "actual_dc": round(act, 2),
                "ai_error_pct": err_pct,
                "within_p10_p90": in_band,
                "legacy_baseline_error_pct": fbl_err_pct,
                "ai_only_snapshot": fbl is None and ccy != "EUR",
            }
        )

    worst_outliers = sorted(
        [m for m in monthly_rows if m["ai_error_pct"] is not None],
        key=lambda m: abs(m["ai_error_pct"]),
        reverse=True,
    )[:2]

    band_coverage_pct = (
        round((band_hits / band_total) * 100.0, 1) if band_total else None
    )

    return json_out(
        {
            "currency": ccy,
            "closed_months": len(hist),
            "overall_ai": overall_ai,
            "bias_direction": bias_direction,
            "months_over_plus_10pct": overall_ai["months_over_10pct"],
            "months_under_minus_10pct": months_under_10pct,
            "band_hits": band_hits,
            "band_total": band_total,
            "band_coverage_pct": band_coverage_pct,
            "recent_3m_ai": recent_ai,
            "recent_3m_full_cycles_ai": recent_full_ai,
            "earlier_months_ai": earlier_ai,
            "trend_signal": trend_signal,
            "legacy_baseline": overall_fbl if has_baseline else None,
            "ai_wape_improvement_vs_legacy_pp": (
                round(overall_fbl["wape_pct"] - overall_ai["wape_pct"], 1)
                if (
                    has_baseline
                    and overall_fbl.get("wape_pct") is not None
                    and overall_ai.get("wape_pct") is not None
                )
                else None
            ),
            "worst_outliers": worst_outliers,
            "monthly_history": monthly_rows,
        }
    )


@tool
@role_tool(READ_ALL)
def analyze_payer_concentration(
    cycle: str,
    currency: str,
) -> str:
    """Inspect top open-invoice customer accounts (KUNNR) for one currency and cycle and compute Top 1 / Top 3 / Top 4 concentration shares and concentration risk tier."""
    ccy = currency.upper()
    # No company_code argument: use the caller's scope (None = all, HM view).
    items = repo.get_drilldown_items(cycle, ccy, scoped_tool_company_code(None))
    if not items:
        return json_out(
            {
                "cycle": cycle,
                "currency": ccy,
                "accounts_found": 0,
                "note": "No account-level open invoice snapshot cached for this currency/cycle.",
            }
        )

    shares = [float(it.get("share_of_layer_pct") or 0.0) for it in items]
    top1 = round(shares[0], 1) if shares else 0.0
    top3 = round(sum(shares[:3]), 1)
    top4 = round(sum(shares[:4]), 1)
    hhi = round(sum((s / 100.0) ** 2 for s in shares) * 10000.0, 0)

    if top1 >= 70.0 or top3 >= 85.0:
        tier = "EXTREME"
    elif top3 >= 50.0 or top4 >= 55.0:
        tier = "HIGH"
    elif top4 >= 30.0:
        tier = "MODERATE"
    else:
        tier = "DIVERSIFIED"

    top_accounts = [
        {
            "account_id": it["account_id"],
            "item_count": int(it["item_count"]),
            "open_amount_dc": round(float(it["open_amount_dc"]), 2),
            "open_amount_eur": round(float(it["open_amount_eur"]), 2),
            "predicted_h1_dc": round(float(it["predicted_h1_dc"]), 2),
            "share_of_open_ar_pct": round(float(it.get("share_of_layer_pct") or 0.0), 1),
        }
        for it in items[:6]
    ]

    return json_out(
        {
            "cycle": cycle,
            "currency": ccy,
            "accounts_sampled": len(items),
            "concentration_tier": tier,
            "top1_share_pct": top1,
            "top3_share_pct": top3,
            "top4_share_pct": top4,
            "hhi_top_sample": hhi,
            "top_accounts": top_accounts,
        }
    )


@tool
@role_tool(READ_ALL)
def inspect_bp_submission_and_overrides(
    cycle: str,
    currency: str,
    company_code: Optional[str] = None,
) -> str:
    """Inspect the Business Partner's current submission status, value, delta vs AI, whether the edit falls outside P10-P90, written reason, review history, and historical AI-vs-human override win rate for this currency."""
    company_code = scoped_tool_company_code(company_code)
    run = repo.get_latest_run(cycle, company_code)
    if not run:
        return json_out({"error": f"Forecast cycle '{cycle}' not found"})

    ccy = currency.upper()
    co = run["company_code"]
    sub = repo.get_current_submission(cycle, co)
    h1_lines = repo.get_forecast_lines(run["run_id"], horizon=1, currency=ccy)
    h1 = h1_lines[0] if h1_lines else None
    sub_line = (
        next((ln for ln in sub["lines"] if ln["currency"] == ccy), None)
        if sub
        else None
    )

    outside_band = False
    if sub_line and h1:
        bp_val = float(sub_line["bp_value_dc"])
        p10 = h1.get("p10_dc")
        p90 = h1.get("p90_dc")
        outside_band = (p10 is not None and bp_val < float(p10)) or (
            p90 is not None and bp_val > float(p90)
        )

    # Cross-check historical AI vs human/legacy baseline accuracy & override direction vs bias
    is_open = is_cycle_open(run, sub)
    hist = _closed_history_for_currency(cycle, ccy, is_open, run["company_code"])
    ai_acc = compute_accuracy_summary(
        [(r["actual_febep_dc"], r["ai_total_dc"]) for r in hist]
    )
    ai_wins = 0
    bp_wins = 0
    ties = 0
    for r in hist:
        fbl = r.get("fbl5n_baseline_dc")
        act = r.get("actual_febep_dc")
        if fbl is not None and act is not None:
            v = verdict_ai_vs_bp(act, r["ai_total_dc"], fbl)
            if v == "AI_CLOSER":
                ai_wins += 1
            elif v == "BP_CLOSER":
                bp_wins += 1
            elif v == "TIE":
                ties += 1

    direction_vs_historical_bias = "NO_EDIT"
    if sub_line and sub_line["is_edited"]:
        delta = float(sub_line["bp_delta_dc"])
        bias = ai_acc.get("bias_pct") or 0.0
        if bias >= 4.0 and delta < 0:
            direction_vs_historical_bias = "OFFSETS_UPWARD_AI_BIAS"
        elif bias >= 4.0 and delta > 0:
            direction_vs_historical_bias = "AMPLIFIES_UPWARD_AI_BIAS"
        elif bias <= -4.0 and delta > 0:
            direction_vs_historical_bias = "OFFSETS_DOWNWARD_AI_BIAS"
        elif bias <= -4.0 and delta < 0:
            direction_vs_historical_bias = "AMPLIFIES_DOWNWARD_AI_BIAS"
        else:
            direction_vs_historical_bias = "NEUTRAL_BIAS_CONTEXT"

    versions = repo.list_submission_versions(cycle, co)
    prior_reviews = [
        {
            "version_no": v["version_no"],
            "status": v["status"],
            "reviewed_by": v.get("reviewed_by"),
            "review_comment": v.get("review_comment"),
        }
        for v in versions
        if v.get("review_comment")
    ]

    return json_out(
        {
            "cycle": cycle,
            "company_code": co,
            "currency": ccy,
            "submission_status": sub["status"] if sub else "NONE",
            "version_no": sub["version_no"] if sub else 0,
            "owner_user": sub["owner_user"] if sub else None,
            "is_edited": bool(sub_line["is_edited"]) if sub_line else False,
            "ai_baseline_dc": round(float(sub_line["ai_baseline_dc"]), 2) if sub_line else None,
            "bp_value_dc": round(float(sub_line["bp_value_dc"]), 2) if sub_line else None,
            "bp_delta_dc": round(float(sub_line["bp_delta_dc"]), 2) if sub_line else 0.0,
            "bp_delta_pct": round(float(sub_line["bp_delta_pct"]), 2) if sub_line else 0.0,
            "outside_p10_p90": outside_band,
            "bp_reason": sub_line.get("bp_reason") if sub_line else None,
            "edit_source": sub_line.get("edit_source") if sub_line else None,
            "direction_vs_historical_bias": direction_vs_historical_bias,
            "historical_ai_vs_legacy_scoreboard": {
                "ai_closer": ai_wins,
                "legacy_or_bp_closer": bp_wins,
                "ties": ties,
            },
            "prior_review_comments": prior_reviews,
        }
    )


@tool
@role_tool(READ_ALL)
def get_active_risk_alerts(
    cycle: str,
    currency: Optional[str] = None,
    company_code: Optional[str] = None,
) -> str:
    """Return active proactive cash-risk alerts for a cycle, optionally filtered to one currency plus entity-wide alerts (pending submission, stale sales plan)."""
    company_code = scoped_tool_company_code(company_code)
    run = repo.get_latest_run(cycle, company_code)
    if not run:
        return json_out({"error": f"Forecast cycle '{cycle}' not found"})

    h1_lines = repo.get_forecast_lines(run["run_id"], horizon=1)
    sub = repo.get_current_submission(cycle, run["company_code"])
    is_open = is_cycle_open(run, sub)
    all_h1_hist = [
        r
        for r in repo.get_all_latest_h1_lines(run["company_code"])
        if not (is_open and r["origin_cycle"] >= cycle)
    ]
    alerts = build_risk_alerts(
        run=run,
        h1_lines=h1_lines,
        submission=sub,
        all_h1_history=all_h1_hist,
    )
    if currency:
        ccy = currency.upper()
        alerts = [
            a
            for a in alerts
            if a["currency"] in (ccy, "ALL", "ALL_FX")
        ]
    compact = [
        {
            "id": a["id"],
            "severity": a["severity"],
            "category": a["category"],
            "currency": a["currency"],
            "title": a["title"],
            "signal": a["signal"],
            "exposure_eur": a["exposure_eur"],
            "baseline_vs_current": a["baseline_vs_current"],
            "action_target": a["action_target"],
        }
        for a in alerts
    ]
    return json_out({"cycle": cycle, "alerts_count": len(compact), "alerts": compact})


@tool
@role_tool(OVERSIGHT)
def inspect_sales_plan_and_bank_evidence(
    cycle: str,
    currency: str,
) -> str:
    """Inspect entity-level sales-plan snapshot freshness and billing ratios plus bank-statement evidence summary (linked customer receipts vs excluded GL-only transfers)."""
    ccy = currency.upper()
    org_rows = repo.get_org_detail(cycle, scoped_tool_company_code(None))
    ages = [int(r["snapshot_age_days"]) for r in org_rows if r.get("snapshot_age_days") is not None]
    total_plan_eur = round(sum(float(r["plan_eur"]) for r in org_rows if int(r["horizon_k"]) == 1), 2)
    total_orders_eur = round(sum(float(r["b_eur"]) for r in org_rows if int(r["horizon_k"]) == 1), 2)
    total_unordered_eur = round(
        sum(float(r["forecast_c_eur"]) for r in org_rows if int(r["horizon_k"]) == 1), 2
    )

    evidence = repo.list_bank_evidence(limit=200, company_code=scoped_tool_company_code(None))
    ccy_ev = [e for e in evidence if e["currency"] == ccy]
    excluded = [e for e in ccy_ev if not e["included_in_actuals"]]
    included = [e for e in ccy_ev if e["included_in_actuals"]]

    return json_out(
        {
            "cycle": cycle,
            "currency": ccy,
            "sales_plan_context": {
                "sales_org_rows": len(org_rows),
                "max_snapshot_age_days": max(ages) if ages else None,
                "is_older_than_cycle_month": any(str(r.get("snapshot_date") or cycle)[:7] < cycle for r in org_rows),
                "next_month_entity_plan_eur": total_plan_eur,
                "next_month_entity_open_orders_eur": total_orders_eur,
                "next_month_entity_unordered_plan_eur": total_unordered_eur,
            },
            "bank_evidence_for_currency": {
                "records_count": len(ccy_ev),
                "included_customer_receipts_count": len(included),
                "included_customer_receipts_total_dc": round(sum(float(e["amount_dc"]) for e in included), 2),
                "excluded_gl_only_count": len(excluded),
                "excluded_gl_only_total_dc": round(sum(float(e["amount_dc"]) for e in excluded), 2),
            },
        }
    )


@tool
@role_tool(READ_ALL)
def get_cycle_monitoring_summary(
    cycle: str,
    segment: str = "hedged_fx",
    company_code: Optional[str] = None,
) -> str:
    """Return the monitoring headline of one cycle and entity: submission status, next-month AI vs BP totals in EUR, AI and legacy accuracy over the matched months (wape_by_currency_pct does not net the currencies and is the headline on screen; wape_pct nets them), edited lines, per-currency next-month values with confidence and accuracy, forward horizon totals and active risk alerts. segment is 'hedged_fx' (non-EUR currencies only) or 'all_incl_eur'."""
    company_code = scoped_tool_company_code(company_code)
    if segment not in ("hedged_fx", "all_incl_eur"):
        segment = "hedged_fx"
    caller = current_agent_caller()
    payload = build_monitoring_payload(
        cycle=cycle,
        segment=segment,
        company_code=company_code,
        target_role=caller.active_role.value if caller else "hedge_manager",
    )
    run = payload["run"]
    currencies = [
        {
            "currency": c["currency"],
            "is_hedged_fx": c["is_hedged_fx"],
            "next_month_ai_dc": round_or_none(c["next_month_ai_dc"]),
            "next_month_ai_eur": round_or_none(c["next_month_ai_eur"]),
            "next_month_bp_dc": round_or_none(c["next_month_bp_dc"]),
            "bp_is_edited": c["bp_is_edited"],
            "bp_delta_pct": c["bp_delta_pct"],
            "confidence_tier": c["confidence_tier"],
            "p10_dc": round_or_none(c.get("p10_dc")),
            "p90_dc": round_or_none(c.get("p90_dc")),
            "ai_wape_pct": (c.get("ai_accuracy") or {}).get("wape_pct"),
            "ai_bias_pct": (c.get("ai_accuracy") or {}).get("bias_pct"),
            "legacy_wape_pct": (c.get("fbl5n_accuracy") or {}).get("wape_pct"),
            "matched_months": (c.get("ai_accuracy") or {}).get("matched_months"),
        }
        for c in payload["currencies"]
    ]
    alerts = [
        {
            "id": a["id"],
            "severity": a["severity"],
            "category": a["category"],
            "currency": a["currency"],
            "title": a["title"],
            "exposure_eur": a.get("exposure_eur"),
        }
        for a in payload["alerts"]
    ]
    return json_out(
        {
            "cycle": cycle,
            "company_code": run["company_code"],
            "cutoff_date": run.get("cutoff_date"),
            "segment": segment,
            "submission_status": payload["submission_status"],
            "submission_version": payload["submission_version"],
            "kpis": payload["kpis"],
            "currencies": currencies,
            "portfolio_horizons": payload["portfolio_horizons"],
            "alerts": alerts,
        }
    )


@tool
@role_tool(READ_ALL)
def get_currency_drilldown(
    cycle: str,
    currency: str,
    company_code: Optional[str] = None,
) -> str:
    """Return the detailed breakdown of one currency in one cycle: the four forecast sources (open invoices, open sales orders, sales plan, unlinked cash) with amounts and shares, uncertainty drivers, P10/P33/P50/P90, the AI invoice postings with their own P10-P90 range and uncertainty drivers, forward horizons, the Business Partner line and the top open-invoice customer accounts."""
    company_code = scoped_tool_company_code(company_code)
    # No customer names: they are for the screen only and must not reach the language model.
    payload = build_drilldown_payload(cycle, currency, company_code, include_customer_names=False)
    caller = current_agent_caller()
    # Sales-org rows have no company code yet: only global-view roles see them.
    show_sales_org = caller is None or caller.active_role in OVERSIGHT
    horizons = [
        {
            "horizon": int(h["horizon"]),
            "target_month": h["target_month"],
            "ai_total_dc": round_or_none(h["ai_total_dc"]),
            "p10_dc": round_or_none(h.get("p10_dc")),
            "p90_dc": round_or_none(h.get("p90_dc")),
            "confidence_tier": h.get("confidence_tier"),
            "ai_invoices_dc": round_or_none(h.get("ai_invoices_dc")),
            "inv_p10_dc": round_or_none(h.get("inv_p10_dc")),
            "inv_p90_dc": round_or_none(h.get("inv_p90_dc")),
            "inv_confidence_tier": h.get("inv_confidence_tier"),
        }
        for h in payload["horizons"]
    ]
    bp_line = payload.get("bp_line")
    accounts = [
        {
            "account_id": it["account_id"],
            "layer": it.get("layer"),
            "item_count": int(it["item_count"]),
            "open_amount_dc": round_or_none(it["open_amount_dc"]),
            "predicted_h1_dc": round_or_none(it["predicted_h1_dc"]),
            "avg_payment_delay_days": round_or_none(it.get("avg_payment_delay_days"), 1),
            "share_of_open_ar_pct": round_or_none(it.get("share_of_layer_pct"), 1),
        }
        for it in payload["open_item_accounts"][:10]
    ]
    result: Dict[str, Any] = {
        "cycle": cycle,
        "currency": payload["currency"],
        "company_code": payload["company_code"],
        "target_month": payload["target_month"],
        "ai_total_dc": round_or_none(payload["ai_total_dc"]),
        "ai_total_eur": round_or_none(payload["ai_total_eur"]),
        "p10_dc": round_or_none(payload.get("p10_dc")),
        "p33_dc": round_or_none(payload.get("p33_dc")),
        "p50_dc": round_or_none(payload.get("p50_dc")),
        "p90_dc": round_or_none(payload.get("p90_dc")),
        "confidence_tier": payload["confidence_tier"],
        "confidence_reason": payload["confidence_reason"],
        "components": [
            {"source": c["label"], "amount_dc": round_or_none(c["amount_dc"]), "share_pct": c["share_pct"]}
            for c in payload["components"]
        ],
        "variance_drivers": payload["variance_drivers"],
        # Invoice postings of the next month (layers B + C before the invoice-to-cash step) and its range.
        "ai_invoices_dc": round_or_none(payload.get("ai_invoices_dc")),
        "inv_p10_dc": round_or_none(payload.get("inv_p10_dc")),
        "inv_p33_dc": round_or_none(payload.get("inv_p33_dc")),
        "inv_p90_dc": round_or_none(payload.get("inv_p90_dc")),
        "inv_confidence_tier": payload.get("inv_confidence_tier"),
        "invoice_variance_drivers": payload["invoice_variance_drivers"],
        "horizons": horizons,
        "bp_line": (
            {
                "bp_value_dc": round_or_none(bp_line["bp_value_dc"]),
                "is_edited": bool(bp_line["is_edited"]),
                "bp_delta_pct": bp_line.get("bp_delta_pct"),
                "bp_reason": bp_line.get("bp_reason"),
            }
            if bp_line
            else None
        ),
        "top_open_invoice_accounts": accounts,
        "granularity_note": payload["granularity_note"],
    }
    if show_sales_org:
        result["sales_org_plan_detail"] = payload["sales_org_plan_detail"][:10]
    return json_out(result)
