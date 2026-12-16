"""Proactive risk-alert engine computed dynamically from live HANA data.

Four deterministic, auditable rules:
1. ``LARGE_BP_OVERRIDE`` — BP adjustment exceeds ±10% of AI forecast or falls
   outside the calibrated ``[P10, P90]`` interval.
2. ``OVERHEDGING_DRIFT`` — Historical currency WAPE > 18% (HIGH if > 25%) or
   over-hedging (>+10% above bank receipts) occurs in >30% of closed months.
3. ``LOW_CONFIDENCE_OR_STALE_PLAN`` — Calibrated 80% half-width exceeds 35% of
   forecast or the sales-plan snapshot is flagged (of a month before the cut-off).
4. ``PENDING_SUBMISSION`` — Active cycle submission has not yet been submitted
   or is awaiting BP revision after Hedge Manager rejection.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .metrics_service import compute_accuracy_summary

SEV_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def build_risk_alerts(
    *,
    run: Dict[str, Any],
    h1_lines: List[Dict[str, Any]],
    submission: Optional[Dict[str, Any]],
    all_h1_history: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Evaluate all four alert rules for the selected cycle and return sorted cards.

    Args:
        run: forecast run of the cycle.
        h1_lines: its lines of the next month.
        submission: current submission of the Business Partner, if any.
        all_h1_history: next-month lines of past cycles. The lines of other companies and of the older
            month-end model are ignored.

    Returns:
        Alert cards, the most severe first.
    """
    alerts: List[Dict[str, Any]] = []
    cycle = run["origin_cycle"]
    company_code = run["company_code"]

    # Historical sparklines & WAPE per currency (closed months before/up to cycle)
    hist_by_ccy: Dict[str, List[Dict[str, Any]]] = {}
    for row in all_h1_history:
        if row.get("actual_febep_dc") is not None and row["company_code"] == company_code and not row["is_month_end_model"]:
            hist_by_ccy.setdefault(row["currency"], []).append(row)

    sub_by_ccy = {
        ln["currency"]: ln for ln in (submission.get("lines") if submission else [])
    }

    # Rule 4: Pending submission or awaiting revision
    if submission and submission["status"] in ("DRAFT", "CHANGES_REQUESTED"):
        total_fx_eur = round(
            sum(float(ln["ai_total_eur"]) for ln in h1_lines if ln["is_hedged_fx"]), 2
        )
        is_rev = submission["status"] == "CHANGES_REQUESTED"
        alerts.append(
            {
                "id": f"pending-{cycle}-{company_code}",
                "severity": "HIGH" if is_rev else "MEDIUM",
                "category": "PENDING_SUBMISSION",
                "currency": "ALL_FX",
                "company_code": company_code,
                "title": (
                    f"{company_code} revision pending after rejection"
                    if is_rev
                    else f"{company_code} forecast submission still in draft"
                ),
                "signal": (
                    f"Hedge Manager requested changes on v{submission['version_no']}; BP has not resubmitted yet."
                    if is_rev
                    else f"Cycle {cycle} (cut-off {run['cutoff_date']}) has not been submitted by Business Partner."
                ),
                "exposure_dc": total_fx_eur,
                "exposure_eur": total_fx_eur,
                "baseline_vs_current": submission["status"],
                "sparkline": [],
                "recommended_action": "Send completion nudge to Business Partner",
                "action_target": "nudge",
            }
        )

    # Rule 3a: Stale sales-plan snapshot
    if run.get("plan_role") == "FLAGGED":
        total_eur = round(sum(float(ln["ai_total_eur"]) for ln in h1_lines), 2)
        alerts.append(
            {
                "id": f"stale-plan-{cycle}",
                "severity": "HIGH",
                "category": "LOW_CONFIDENCE_OR_STALE_PLAN",
                "currency": "ALL",
                "company_code": company_code,
                "title": f"Stale sales-plan snapshot for cycle {cycle}",
                "signal": (
                    f"Sales-plan snapshot ({run.get('plan_snapshot_date') or 'unknown'}) is not of the month "
                    f"of cut-off {run['cutoff_date']}; forward horizons carry elevated volume uncertainty."
                ),
                "exposure_dc": total_eur,
                "exposure_eur": total_eur,
                "baseline_vs_current": "FLAGGED (older plan)",
                "sparkline": [],
                "recommended_action": "Review the sales plan, or run the full forecast with the recent-average variant",
                "action_target": "recalculate",
            }
        )

    for ln in h1_lines:
        ccy = ln["currency"]
        ai_dc = float(ln["ai_total_dc"])
        fx = float(ln["fx_rate_to_eur"])
        p10 = ln.get("p10_dc")
        p90 = ln.get("p90_dc")
        hw80 = ln.get("half_width_80_dc")
        ccy_hist = hist_by_ccy.get(ccy, [])
        spark = [
            round(float(r["ai_total_dc"]) / max(float(r["actual_febep_dc"]), 1.0) * 100.0, 1)
            for r in ccy_hist[-6:]
            if float(r["actual_febep_dc"] or 0) > 0
        ]

        # Rule 1: Large BP override or outside calibrated [P10, P90]
        sl = sub_by_ccy.get(ccy)
        if sl and sl.get("is_edited"):
            bp_dc = float(sl["bp_value_dc"])
            delta_dc = float(sl["bp_delta_dc"])
            delta_pct = float(sl["bp_delta_pct"])
            outside_band = (
                (p10 is not None and bp_dc < float(p10))
                or (p90 is not None and bp_dc > float(p90))
            )
            if abs(delta_pct) > 10.0 or outside_band:
                sev = "HIGH" if (abs(delta_pct) > 15.0 or outside_band) else "MEDIUM"
                alerts.append(
                    {
                        "id": f"override-{cycle}-{ccy}",
                        "severity": sev,
                        "category": "LARGE_BP_OVERRIDE",
                        "currency": ccy,
                        "company_code": company_code,
                        "title": f"Large BP override on {ccy} ({delta_pct:+.1f}%)",
                        "signal": (
                            f"BP adjusted {ccy} outside the AI P10–P90 range: {ai_dc:,.0f} -> {bp_dc:,.0f} {ccy}."
                            if outside_band
                            else f"BP adjusted {ccy} by {delta_pct:+.1f}% vs AI baseline ({ai_dc:,.0f} -> {bp_dc:,.0f} {ccy})."
                        ),
                        "exposure_dc": abs(delta_dc),
                        "exposure_eur": round(abs(delta_dc) * fx, 2),
                        "baseline_vs_current": f"{delta_dc:+,.0f} {ccy} ({delta_pct:+.1f}%)",
                        "sparkline": spark,
                        "recommended_action": "Inspect BP reasoning in Consolidation before approval",
                        "action_target": "consolidation",
                    }
                )

        # Rule 2: Historical WAPE drift / over-hedging risk
        if len(ccy_hist) >= 3:
            acc = compute_accuracy_summary(
                [(r["actual_febep_dc"], r["ai_total_dc"]) for r in ccy_hist]
            )
            wape = acc["wape_pct"] or 0.0
            over_ratio = (acc["months_over_10pct"] / acc["n_months"]) if acc["n_months"] else 0.0
            if wape > 18.0 or over_ratio > 0.30:
                sev = "HIGH" if (wape > 25.0 or over_ratio > 0.45) else "MEDIUM"
                alerts.append(
                    {
                        "id": f"drift-{cycle}-{ccy}",
                        "severity": sev,
                        "category": "OVERHEDGING_DRIFT",
                        "currency": ccy,
                        "company_code": company_code,
                        "title": f"Historical AI accuracy drift in {ccy} (WAPE {wape:.1f}%)",
                        "signal": (
                            f"Across {acc['n_months']} past closed cycles, AI forecasts for {ccy} had {wape:.1f}% WAPE "
                            f"(bias {acc['bias_pct']:+.1f}%) and {acc['months_over_10pct']}/{acc['n_months']} "
                            f"months >+10% above actual bank receipts."
                        ),
                        "exposure_dc": ai_dc,
                        "exposure_eur": float(ln["ai_total_eur"]),
                        "baseline_vs_current": f"Past AI WAPE {wape:.1f}% · Bias {acc['bias_pct']:+.1f}%",
                        "sparkline": spark,
                        "recommended_action": f"Check {ccy} payer concentration & drill-down before hedging",
                        "action_target": "drilldown",
                    }
                )

        # Rule 3b: Wide P10-P90 uncertainty band (>35% half-width) for the active upcoming forecast
        if hw80 is not None and ai_dc > 1.0:
            rel_w = float(hw80) / ai_dc
            if rel_w > 0.35:
                alerts.append(
                    {
                        "id": f"wide-band-{cycle}-{ccy}",
                        "severity": "MEDIUM",
                        "category": "LOW_CONFIDENCE_OR_STALE_PLAN",
                        "currency": ccy,
                        "company_code": company_code,
                        "title": f"Wide forward P10–P90 band on {ccy} (±{rel_w * 100:.1f}%)",
                        "signal": (
                            f"For upcoming month {ln['target_month']}, the AI P10–P90 range spans "
                            f"{float(p10 or 0):,.0f} to {float(p90 or 0):,.0f} {ccy} (confidence: {ln['confidence_tier']})."
                        ),
                        "exposure_dc": float(hw80),
                        "exposure_eur": round(float(hw80) * fx, 2),
                        "baseline_vs_current": f"Forward ±{rel_w * 100:.1f}% (P10–P90)",
                        "sparkline": spark,
                        "recommended_action": "Consider prudent P33 reference or verify open items",
                        "action_target": "drilldown",
                    }
                )

    alerts.sort(key=lambda a: (SEV_RANK.get(a["severity"], 9), -(a.get("exposure_eur") or 0.0)))
    return alerts
