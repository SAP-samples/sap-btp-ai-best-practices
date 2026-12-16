"""Monitoring, currency drill-down and cycle list payloads (shared by API and AI agent).

These functions hold the business logic that used to live inside
``app.routers.forecasts``. The routers and the AI chat assistant tools both
call them, so the numbers a user sees on screen and the numbers the assistant
quotes always come from the same code.

Company-code scope is NOT checked here: callers pass a company code they have
already validated (``app.authz.require_company_scope`` in routers,
``app.authz.scoped_tool_company_code`` in agent tools).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..db import repository as repo
from ..fx.reporting import ReportingRates
from .alerts_service import build_risk_alerts
from .cycle_state import is_cycle_open, sent_lines
from .errors import NotFoundError
from .invoice_view import currency_invoice_series, portfolio_invoice_series
from .metrics_service import compare_forecasts
from .total_bands import stored_total_bands, total_band


def band_info(row: Dict[str, Any]) -> Dict[str, Any]:
    """Calibration state of a forecast line's P10-P90 band (docs/band-calibration-backfill.md).

    Args:
        row: forecast line dict (lower-case column names).

    Returns:
        band_k_source (PRIOR, SHRUNK_*, EXACT, EOM_ROLLING, APP_RECALIBRATE or None),
        band_n_past (past forecasts of the same currency and horizon) and band_n_donor (of which
        borrowed from the variant without sales plan).
    """
    n_ex = row.get("band_n_past_exact")
    n_don = row.get("band_n_past_donor")
    return {
        "band_k_source": row.get("band_k_source"),
        "band_n_past": int(n_ex) if n_ex is not None else None,
        "band_n_donor": int(n_don) if n_don is not None else None,
    }


def list_visible_cycles(allowed_company_codes: Optional[Sequence[str]]) -> Dict[str, Any]:
    """List forecast workflow cycles (newest first) that have a submission.

    Args:
        allowed_company_codes: Company codes the caller is limited to, or
            ``None`` for a global view (Hedge Manager, Auditor).

    Returns:
        ``{"cycles": [...], "default_cycle": str | None}``. The default is the newest open cycle, or the
        newest one when all are closed. Each cycle row
        carries ``origin_cycle``, ``company_code`` and the submission status.
    """
    cycles = [c for c in repo.list_cycles() if c.get("submission_id") is not None]
    # Business Partners only list the cycles of their own company codes.
    if allowed_company_codes is not None:
        cycles = [c for c in cycles if c["company_code"] in allowed_company_codes]
    newest_open = next((c for c in cycles if not c["is_historical"]), cycles[0] if cycles else None)
    return {"cycles": cycles, "default_cycle": newest_open["origin_cycle"] if newest_open else None}


def build_monitoring_payload(
    cycle: str,
    segment: str,
    company_code: Optional[str],
    target_role: str,
) -> Dict[str, Any]:
    """Build monitoring KPIs, series, horizon cards, per-currency rows and risk alerts.

    Args:
        cycle: Forecast cycle (``YYYY-MM``).
        segment: ``hedged_fx`` (non-EUR only) or ``all_incl_eur``.
        company_code: Validated company code, or ``None`` for "latest run of any
            company" (global-view users only).
        target_role: Active role of the caller; used to flag alerts that already
            have stored AI guidance for that role.

    Returns:
        The ``GET /api/cycles/{cycle}/monitoring`` payload.

    Raises:
        NotFoundError: No forecast run exists for the cycle.
    """
    run = repo.get_latest_run(cycle, company_code)
    if not run:
        raise NotFoundError(f"Forecast cycle '{cycle}' not found")

    all_cycle_lines = repo.get_forecast_lines(run["run_id"])
    h1_lines = [ln for ln in all_cycle_lines if int(ln["horizon"]) == 1]
    sub = repo.get_current_submission(cycle, run["company_code"])
    # Accuracy history of the same company code as the displayed run.
    all_h1_hist = repo.get_all_latest_h1_lines(run["company_code"])

    # A draft that was never sent before its month closed is not a forecast of the BP.
    sub_by_ccy = sent_lines(sub)
    never_sent = sub is not None and not sub_by_ccy

    # Filter lines for portfolio headline according to segment toggle
    def _in_segment(ccy: str) -> bool:
        return True if segment == "all_incl_eur" else (ccy != "EUR")

    is_active_open = is_cycle_open(run, sub)

    # BP expected invoice postings (open item exposure) of the open cycle come from the current
    # submission; closed cycles keep the historical BP value in the invoice-posting series.
    open_bp_invoices = (
        {ccy: sl.get("bp_invoices_dc") for ccy, sl in sub_by_ccy.items()} if is_active_open and sub else None
    )

    seg_h1 = [ln for ln in h1_lines if _in_segment(ln["currency"])]
    next_month_ai_eur = round(sum(float(ln["ai_total_eur"]) for ln in seg_h1), 2)
    next_month_bp_eur = round(
        sum(
            round(float(sub_by_ccy[ln["currency"]]["bp_value_dc"]) * float(ln["fx_rate_to_eur"]), 2)
            if (ln["currency"] in sub_by_ccy and sub_by_ccy[ln["currency"]]["is_edited"])
            else float(ln["ai_total_eur"])
            for ln in seg_h1
        ),
        2,
    )

    total_bands = stored_total_bands([run["run_id"], *(r["run_id"] for r in all_h1_hist)], segment)

    # Historical portfolio series (closed H=1 cycles up to selected cycle)
    by_cycle_hist: Dict[str, Dict[str, float]] = {}
    for row in all_h1_hist:
        if not _in_segment(row["currency"]):
            continue
        tm = row["target_month"]
        is_row_open_future = is_active_open and row["origin_cycle"] >= cycle
        bucket = by_cycle_hist.setdefault(
            tm,
            {
                "origin_cycle": row["origin_cycle"],
                "target_month": tm,
                "actual_eur": 0.0,
                "ai_eur": 0.0,
                "fbl5n_eur": 0.0,
                "rows": [],
                "has_actual": 0,
                "has_fbl5n": 0,
                "missing_fbl5n": 0,
            },
        )
        bucket["ai_eur"] += float(row["ai_total_eur"])
        bucket["rows"].append(row)
        if not is_row_open_future and row.get("actual_febep_eur") is not None:
            bucket["actual_eur"] += float(row["actual_febep_eur"])
            bucket["has_actual"] = 1
        if row.get("fbl5n_baseline_eur") is not None:
            bucket["fbl5n_eur"] += float(row["fbl5n_baseline_eur"])
            bucket["has_fbl5n"] = 1
        else:
            bucket["missing_fbl5n"] = 1

    # Add BP submissions across historical cycles for comparison
    portfolio_series = []
    for tm in sorted(by_cycle_hist.keys()):
        b = by_cycle_hist[tm]
        is_future = is_active_open and b["origin_cycle"] >= cycle
        band = total_band(b["rows"], total_bands)
        act_v = round(b["actual_eur"], 2) if (b["has_actual"] and not is_future) else None
        ai_v = round(b["ai_eur"], 2)
        # Only report the legacy baseline total when every currency in the segment has a baseline (6 Hedged FX)
        fbl_v = (
            round(b["fbl5n_eur"], 2)
            if (b["has_fbl5n"] and not b["missing_fbl5n"])
            else None
        )
        bp_v = next_month_bp_eur if b["origin_cycle"] == cycle and not never_sent else fbl_v
        portfolio_series.append(
            {
                "origin_cycle": b["origin_cycle"],
                "target_month": tm,
                "actual": act_v,
                "ai_forecast": ai_v,
                "bp_forecast": bp_v,
                "fbl5n_baseline": fbl_v,
                "p10": band["p10"],
                "p90": band["p90"],
                "band_is_approximate": band["is_approximate"],
                "is_future": is_future,
                "is_month_end_model": any(r["is_month_end_model"] for r in b["rows"]),
            }
        )

    # Append forward horizons (h >= 2) of the selected cycle to portfolio series
    horizons_available = sorted({int(ln["horizon"]) for ln in all_cycle_lines})
    for h in horizons_available:
        if h == 1:
            continue
        h_rows = [ln for ln in all_cycle_lines if int(ln["horizon"]) == h and _in_segment(ln["currency"])]
        if not h_rows:
            continue
        tm = h_rows[0]["target_month"]
        if any(p["target_month"] == tm for p in portfolio_series):
            continue
        band = total_band(h_rows, total_bands)
        portfolio_series.append(
            {
                "origin_cycle": cycle,
                "target_month": tm,
                "actual": None,
                "ai_forecast": round(sum(float(r["ai_total_eur"]) for r in h_rows), 2),
                "bp_forecast": None,
                "fbl5n_baseline": None,
                "p10": band["p10"],
                "p90": band["p90"],
                "band_is_approximate": band["is_approximate"],
                "is_future": True,
            }
        )
    portfolio_series.sort(key=lambda x: x["target_month"])

    # Closed months of the indicators: not the open cycle and not the older month-end model.
    closed_hist = [r for r in all_h1_hist if not (is_active_open and r["origin_cycle"] >= cycle) and not r["is_month_end_model"]]
    ai_acc, fbl_acc = compare_forecasts(
        {"month": r["target_month"], "actual": r.get("actual_febep_eur"), "ai": r["ai_total_eur"], "other": r.get("fbl5n_baseline_eur")}
        for r in closed_hist
        if _in_segment(r["currency"])
    )

    # Per-currency rows (for left list + chart + hedge effectiveness table)
    # Each point carries the rate of the run that produced it (fx_rate_to_reporting), so the
    # reporting-currency switch converts it exactly like the stored EUR portfolio figures.
    reporting = ReportingRates(run["company_code"])

    def _rep_rate(row: Dict[str, Any]) -> Optional[float]:
        return reporting.rate(row["currency"], row["origin_cycle"], row.get("fx_rate_to_eur"))

    currency_items = []
    for ln in h1_lines:
        ccy = ln["currency"]
        hist_ccy = [r for r in all_h1_hist if r["currency"] == ccy]
        ccy_ai_acc, ccy_fbl_acc = compare_forecasts(
            {"month": r["target_month"], "actual": r.get("actual_febep_dc"), "ai": r["ai_total_dc"], "other": r.get("fbl5n_baseline_dc")}
            for r in closed_hist
            if r["currency"] == ccy
        )
        sl = sub_by_ccy.get(ccy)
        series = []
        for r in hist_ccy:
            is_cur = r["origin_cycle"] == cycle
            hide_act = is_active_open and r["origin_cycle"] >= cycle
            series.append(
                {
                    "origin_cycle": r["origin_cycle"],
                    "target_month": r["target_month"],
                    "actual": None if hide_act else r.get("actual_febep_dc"),
                    "ai_forecast": r["ai_total_dc"],
                    "bp_forecast": (
                        float(sl["bp_value_dc"]) if (is_cur and sl) else r.get("fbl5n_baseline_dc")
                    ),
                    "fbl5n_baseline": r.get("fbl5n_baseline_dc"),
                    "p10": r.get("p10_dc"),
                    "p90": r.get("p90_dc"),
                    "is_future": is_cur,
                    "is_month_end_model": r["is_month_end_model"],
                    "fx_rate_to_reporting": _rep_rate(r),
                    **band_info(r),
                }
            )
        # Forward horizons for this currency
        ccy_horizons = [r for r in all_cycle_lines if r["currency"] == ccy]
        for fr in ccy_horizons:
            if int(fr["horizon"]) == 1:
                continue
            if any(p["target_month"] == fr["target_month"] for p in series):
                continue
            series.append(
                {
                    "origin_cycle": cycle,
                    "target_month": fr["target_month"],
                    "actual": None,
                    "ai_forecast": fr["ai_total_dc"],
                    "bp_forecast": None,
                    "fbl5n_baseline": None,
                    "p10": fr.get("p10_dc"),
                    "p90": fr.get("p90_dc"),
                    "is_future": True,
                    "fx_rate_to_reporting": reporting.rate(ccy, cycle, fr.get("fx_rate_to_eur")),
                    **band_info(fr),
                }
            )
        series.sort(key=lambda x: x["target_month"])

        horizon_cards = [
            {
                "horizon": int(fr["horizon"]),
                "target_month": fr["target_month"],
                "ai_total_dc": fr["ai_total_dc"],
                "ai_total_eur": fr["ai_total_eur"],
                "p10_dc": fr.get("p10_dc"),
                "p33_dc": fr.get("p33_dc"),
                "p90_dc": fr.get("p90_dc"),
                "confidence_tier": fr["confidence_tier"],
                "confidence_reason": fr["confidence_reason"],
                **band_info(fr),
            }
            for fr in sorted(ccy_horizons, key=lambda x: int(x["horizon"]))
        ]

        currency_items.append(
            {
                "currency": ccy,
                "is_hedged_fx": bool(ln["is_hedged_fx"]),
                "next_month_ai_dc": ln["ai_total_dc"],
                "next_month_ai_eur": ln["ai_total_eur"],
                "next_month_bp_dc": float(sl["bp_value_dc"]) if sl else ln["ai_total_dc"],
                "bp_is_edited": bool(sl["is_edited"]) if sl else False,
                "bp_delta_pct": float(sl["bp_delta_pct"]) if sl else 0.0,
                "confidence_tier": ln["confidence_tier"],
                "confidence_reason": ln["confidence_reason"],
                "p10_dc": ln.get("p10_dc"),
                "p90_dc": ln.get("p90_dc"),
                **band_info(ln),
                "fx_rate_to_eur": ln["fx_rate_to_eur"],
                "fx_rate_to_reporting": reporting.rate(ccy, cycle, ln.get("fx_rate_to_eur")),
                "ai_accuracy": ccy_ai_acc,
                "fbl5n_accuracy": ccy_fbl_acc,
                "sparkline": [p["ai_forecast"] for p in series[-6:]],
                "series": series,
                # Open item exposure (expected invoice postings): AI vs BP vs actual invoices posted
                "invoice_series": currency_invoice_series(hist_ccy, cycle, is_active_open, open_bp_invoices, _rep_rate),
                "horizons": horizon_cards,
            }
        )

    # Portfolio horizon cards
    portfolio_horizons = []
    for h in horizons_available:
        h_rows = [ln for ln in all_cycle_lines if int(ln["horizon"]) == h and _in_segment(ln["currency"])]
        if not h_rows:
            continue
        ai_eur = round(sum(float(r["ai_total_eur"]) for r in h_rows), 2)
        band = total_band(h_rows, total_bands)
        p10_eur, p90_eur = band["p10"], band["p90"]
        rel_w = ((p90_eur - p10_eur) / 2.0) / max(ai_eur, 1.0)
        tier = "Low" if (run.get("plan_role") == "FLAGGED" and h >= 2) or rel_w > 0.35 else ("High" if rel_w <= 0.20 else "Medium")
        portfolio_horizons.append(
            {
                "horizon": h,
                "target_month": h_rows[0]["target_month"],
                "ai_total_eur": ai_eur,
                "p10_eur": p10_eur,
                "p90_eur": p90_eur,
                "band_is_approximate": band["is_approximate"],
                "confidence_tier": tier,
            }
        )

    alerts = build_risk_alerts(
        run=run,
        h1_lines=seg_h1,
        submission=sub,
        all_h1_history=[
            r
            for r in all_h1_hist
            if not (is_active_open and r["origin_cycle"] >= cycle)
        ],
    )
    ready_alert_ids = repo.list_ready_guidance_alert_ids(
        run_id=run["run_id"],
        target_role=target_role,
    )
    for alert in alerts:
        alert["has_ai_guidance"] = alert["id"] in ready_alert_ids

    return {
        "cycle": cycle,
        "segment": segment,
        "run": run,
        "submission_status": sub["status"] if sub else "DRAFT",
        "submission_version": sub["version_no"] if sub else 1,
        "kpis": {
            "next_month_ai_eur": next_month_ai_eur,
            "next_month_bp_eur": next_month_bp_eur,
            "bp_delta_eur": round(next_month_bp_eur - next_month_ai_eur, 2),
            "ai_accuracy": ai_acc,
            "fbl5n_accuracy": fbl_acc,
            "edited_lines": sum(1 for ln in (sub["lines"] if sub else []) if ln["is_edited"]),
            "total_lines": len(h1_lines),
            "high_risk_alerts": sum(1 for a in alerts if a["severity"] == "HIGH"),
        },
        "portfolio_series": portfolio_series,
        "portfolio_invoice_series": portfolio_invoice_series(
            all_h1_hist, cycle, is_active_open, _in_segment, open_bp_invoices
        ),
        "portfolio_horizons": portfolio_horizons,
        "currencies": currency_items,
        "alerts": alerts,
        "reporting_currency": reporting.reporting,
    }


def invoice_variance_drivers(line: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What drives the uncertainty of the AI invoice postings of one forecast line.

    Args:
        line: forecast line with ``inv_share_var_b`` / ``inv_share_var_plan`` / ``inv_share_var_c0``.

    Returns:
        Three rows ``{key, label, share_pct}``; empty list when the line has no invoice variance split
        (runs made before the invoice range existed).
    """
    keys = ("inv_share_var_b", "inv_share_var_plan", "inv_share_var_c0")
    if all(line.get(k) is None for k in keys):
        return []
    return [
        {"key": "open_orders_vol", "label": "Open Sales Orders Volume", "share_pct": round(float(line.get("inv_share_var_b") or 0.0) * 100.0, 1)},
        {"key": "sales_plan_vol", "label": "Sales Plan Billing", "share_pct": round(float(line.get("inv_share_var_plan") or 0.0) * 100.0, 1)},
        {"key": "recent_average", "label": "Recent-Average New Invoices", "share_pct": round(float(line.get("inv_share_var_c0") or 0.0) * 100.0, 1)},
    ]


def build_drilldown_payload(
    cycle: str, currency: str, company_code: Optional[str], include_customer_names: bool = True
) -> Dict[str, Any]:
    """Build the multi-source breakdown of one currency in one cycle.

    Returns the four source components (open invoices, open orders, sales plan,
    unlinked cash), uncertainty variance drivers, forward horizons, the BP line,
    sales-org plan detail and the top open-invoice accounts.

    Args:
        cycle: Forecast cycle (``YYYY-MM``).
        currency: Document currency (case-insensitive).
        company_code: Validated company code, or ``None`` (global view).
        include_customer_names: add the customer names (``account_name`` per account and the
            ``account_names`` map used by the AI guidance card). The AI agent tools pass False so that
            names never reach the language model.

    Returns:
        The ``GET /api/cycles/{cycle}/lines/{currency}/drilldown`` payload.

    Raises:
        NotFoundError: Unknown cycle, or currency not in the cycle.
    """
    run = repo.get_latest_run(cycle, company_code)
    if not run:
        raise NotFoundError(f"Forecast cycle '{cycle}' not found")

    ccy = currency.upper()
    ccy_lines = repo.get_forecast_lines(run["run_id"], currency=ccy)
    if not ccy_lines:
        raise NotFoundError(f"Currency '{ccy}' not found in cycle '{cycle}'")

    h1 = next((ln for ln in ccy_lines if int(ln["horizon"]) == 1), ccy_lines[0])
    sub = repo.get_current_submission(cycle, run["company_code"])
    sub_line = next(
        (ln for ln in (sub["lines"] if sub else []) if ln["currency"] == ccy), None
    )

    ai_total = float(h1["ai_total_dc"]) or 1.0
    components = [
        {
            "key": "open_invoices",
            "label": "Open Invoices",
            "description": "Posted third-party AR invoices open at cut-off (committed core).",
            "granularity": "Account / Invoice level available in HANA",
            "amount_dc": float(h1["ai_open_invoices"]),
            "share_pct": round((float(h1["ai_open_invoices"]) / ai_total) * 100.0, 1),
        },
        {
            "key": "open_orders",
            "label": "Open Sales Orders",
            "description": "Confirmed sales orders not yet invoiced at cut-off, converted to expected cash.",
            "granularity": "Account / Order level available in HANA",
            "amount_dc": float(h1["ai_open_orders"]),
            "share_pct": round((float(h1["ai_open_orders"]) / ai_total) * 100.0, 1),
        },
        {
            "key": "sales_plan",
            "label": "Sales Plan / Unordered Demand",
            "description": "Expected cash from future orders not yet placed (demand plan × org billing factor α).",
            "granularity": "Aggregated by Sales Organization (no invoice/customer drill-down)",
            "amount_dc": float(h1["ai_sales_plan"]),
            "share_pct": round((float(h1["ai_sales_plan"]) / ai_total) * 100.0, 1),
        },
        {
            "key": "unlinked_cash",
            "label": "Unlinked Cash Receipts",
            "description": "Historical trailing 12-month average of customer bank receipts not directly linked to an invoice.",
            "granularity": "Aggregated by Currency (no invoice/customer drill-down)",
            "amount_dc": float(h1["ai_unlinked_cash"]),
            "share_pct": round((float(h1["ai_unlinked_cash"]) / ai_total) * 100.0, 1),
        },
    ]

    variance_drivers = [
        {"key": "open_invoices", "label": "Open Invoices Timing", "share_pct": round((h1.get("share_var_a") or 0.0) * 100.0, 1)},
        {"key": "payment_curve", "label": "Invoice-to-Cash Timing", "share_pct": round((h1.get("share_var_f_rate") or 0.0) * 100.0, 1)},
        {"key": "open_orders_vol", "label": "Open Sales Orders Volume", "share_pct": round((h1.get("share_var_f_vol_b") or 0.0) * 100.0, 1)},
        {"key": "sales_plan_vol", "label": "Sales Plan Volume", "share_pct": round((h1.get("share_var_f_vol_c") or 0.0) * 100.0, 1)},
        {"key": "unlinked_cash", "label": "Unlinked Cash Receipts", "share_pct": round((h1.get("share_var_u") or 0.0) * 100.0, 1)},
    ]

    invoice_drivers = invoice_variance_drivers(h1)

    org_detail = repo.get_org_detail(cycle, run["company_code"])
    drill_items = repo.get_drilldown_items(cycle, ccy, run["company_code"])
    reporting = ReportingRates(run["company_code"])

    # Customer names (KNA1.NAME1) for the screen only: next to each top account, and as a map that the AI
    # guidance card uses to name the accounts quoted in the agent's text. No name -> the number alone.
    account_names: Dict[str, str] = {}
    if include_customer_names:
        account_names = repo.get_customer_names(run["company_code"], [it["account_id"] for it in drill_items])
        drill_items = [{**it, "account_name": account_names.get(str(it["account_id"]).strip())} for it in drill_items]

    return {
        "cycle": cycle,
        "currency": ccy,
        "company_code": run["company_code"],
        "target_month": h1["target_month"],
        "fx_rate_to_eur": h1["fx_rate_to_eur"],
        "reporting_currency": reporting.reporting,
        "fx_rate_to_reporting": reporting.rate(ccy, cycle, h1.get("fx_rate_to_eur")),
        "ai_total_dc": h1["ai_total_dc"],
        "ai_total_eur": h1["ai_total_eur"],
        "p10_dc": h1.get("p10_dc"),
        "p33_dc": h1.get("p33_dc"),
        "p50_dc": h1.get("p50_dc"),
        "p90_dc": h1.get("p90_dc"),
        **band_info(h1),
        "confidence_tier": h1["confidence_tier"],
        "confidence_reason": h1["confidence_reason"],
        "bp_line": sub_line,
        "components": components,
        "variance_drivers": variance_drivers,
        # Invoice postings (open item exposure) of the next month: AI value, its range and what drives it.
        "ai_invoices_dc": h1.get("ai_invoices_dc"),
        "ai_invoices_eur": round(float(h1["ai_invoices_dc"]) * float(h1["fx_rate_to_eur"]), 2) if h1.get("ai_invoices_dc") is not None else None,
        "inv_p10_dc": h1.get("inv_p10_dc"),
        "inv_p33_dc": h1.get("inv_p33_dc"),
        "inv_p90_dc": h1.get("inv_p90_dc"),
        "inv_confidence_tier": h1.get("inv_confidence_tier"),
        "inv_confidence_reason": h1.get("inv_confidence_reason"),
        "inv_band_k_source": h1.get("inv_band_k_source"),
        "inv_band_n_past": h1.get("inv_band_n_past_obs"),
        "invoice_variance_drivers": invoice_drivers,
        "horizons": ccy_lines,
        "sales_org_plan_detail": org_detail[:20],
        "open_item_accounts": drill_items,
        "account_names": account_names,
        "granularity_note": (
            "Open Invoices and Open Sales Orders are backed by SAP account-level records. "
            "Sales Plan (Sales Organization level) and Unlinked Cash Receipts (Currency level) "
            "are aggregate forecasts and do not break down to individual customers or invoices."
        ),
    }
