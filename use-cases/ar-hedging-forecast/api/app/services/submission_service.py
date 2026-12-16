"""Submission payload enrichment shared by the API routers and the AI agent tools.

``enrich_submission`` used to be ``app.routers.submissions._enrich_submission``.
It is a service now so the consolidation router and the chat assistant tools
build exactly the same submission view as the Business Partner screen.
"""

from __future__ import annotations

from typing import Any, Dict

from ..db import repository as repo
from ..fx.reporting import ReportingRates


def _outside_band(value: Any, low: Any, high: Any) -> bool:
    """True when a value falls below P10 or above P90; False when the value or the band is missing.

    Args:
        value: amount to check (document currency).
        low: P10 of the band.
        high: P90 of the band.

    Returns:
        Whether the value lies outside the band.
    """
    if value is None:
        return False
    return (low is not None and float(value) < float(low)) or (high is not None and float(value) > float(high))


def enrich_submission(sub: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the AI component breakdown, bands, confidence, totals and history to a submission.

    Each line also carries the open item exposure (expected invoice postings): ``ai_invoices_dc``,
    ``bp_invoices_dc`` (stored), ``ai_invoices_eur``, ``bp_invoices_eur`` and
    ``invoices_is_edited`` (derived). ``fx_rate_to_reporting`` converts the line's document-currency
    amounts into the reporting currency for the EUR switch of the edit dialogs (None = no rate).

    Args:
        sub: Submission row with its ``lines`` (from ``repository``).

    Returns:
        The submission plus ``run``, enriched ``lines`` (EUR values, P10/P33/P90,
        ``outside_p10_p90``, invoice range ``inv_p10_dc``/``inv_p33_dc``/``inv_p90_dc`` with
        ``inv_confidence_tier`` and ``invoices_outside_p10_p90``), ``summary`` totals, ``version_history`` and
        ``approval``. This is the payload every submission endpoint returns.
    """
    run = repo.get_latest_run(sub["origin_cycle"], sub["company_code"])
    fc_lines = repo.get_forecast_lines(sub["run_id"], horizon=1)
    fc_by_ccy = {ln["currency"]: ln for ln in fc_lines}
    versions = repo.list_submission_versions(sub["origin_cycle"], sub["company_code"])
    approval = repo.get_approval_for_cycle(sub["origin_cycle"], sub["company_code"])

    reporting = ReportingRates(sub["company_code"])
    enriched_lines = []
    for sl in sub["lines"]:
        fl = fc_by_ccy.get(sl["currency"], {})
        fx = float(fl.get("fx_rate_to_eur") or 1.0)
        ai_inv = sl.get("ai_invoices_dc")
        bp_inv = sl.get("bp_invoices_dc")
        enriched_lines.append(
            {
                **sl,
                "ar_ap": "AR",
                "bg": sub["bg"],
                "ica_third": "Third",
                "company_code": sub["company_code"],
                "is_hedged_fx": bool(fl.get("is_hedged_fx", sl["currency"] != "EUR")),
                "fx_rate_to_eur": fx,
                # Rate of the screen switch: the stored cycle-month rate when the reporting currency is the
                # local one, so switched amounts equal the stored EUR figures (app/fx/reporting.py).
                "fx_rate_to_reporting": reporting.rate(sl["currency"], sub["origin_cycle"], fl.get("fx_rate_to_eur")),
                "ai_open_invoices": float(fl.get("ai_open_invoices") or 0.0),
                "ai_open_orders": float(fl.get("ai_open_orders") or 0.0),
                "ai_sales_plan": float(fl.get("ai_sales_plan") or 0.0),
                "ai_unlinked_cash": float(fl.get("ai_unlinked_cash") or 0.0),
                "ai_total_eur": round(float(sl["ai_baseline_dc"]) * fx, 2),
                "bp_value_eur": round(float(sl["bp_value_dc"]) * fx, 2),
                "bp_delta_eur": round(float(sl["bp_delta_dc"]) * fx, 2),
                # Open item exposure (expected invoice postings), in EUR and with its derived edited state.
                "ai_invoices_eur": round(float(ai_inv) * fx, 2) if ai_inv is not None else None,
                "bp_invoices_eur": round(float(bp_inv) * fx, 2) if bp_inv is not None else None,
                "invoices_is_edited": repo.invoices_differ_from_ai(ai_inv, bp_inv),
                "p10_dc": fl.get("p10_dc"),
                "p33_dc": fl.get("p33_dc"),
                "p90_dc": fl.get("p90_dc"),
                "confidence_tier": fl.get("confidence_tier", "Medium"),
                "confidence_reason": fl.get("confidence_reason", ""),
                # Invoice postings range (H=1 line); None for runs made before the invoice range existed.
                "inv_p10_dc": fl.get("inv_p10_dc"),
                "inv_p33_dc": fl.get("inv_p33_dc"),
                "inv_p90_dc": fl.get("inv_p90_dc"),
                "inv_confidence_tier": fl.get("inv_confidence_tier"),
                "inv_confidence_reason": fl.get("inv_confidence_reason"),
                "invoices_outside_p10_p90": _outside_band(bp_inv, fl.get("inv_p10_dc"), fl.get("inv_p90_dc"))
                if repo.invoices_differ_from_ai(ai_inv, bp_inv) else False,
                "outside_p10_p90": bool(
                    sl["is_edited"]
                    and (
                        (fl.get("p10_dc") is not None and float(sl["bp_value_dc"]) < float(fl["p10_dc"]))
                        or (fl.get("p90_dc") is not None and float(sl["bp_value_dc"]) > float(fl["p90_dc"]))
                    )
                ),
            }
        )

    total_ai_eur = round(sum(r["ai_total_eur"] for r in enriched_lines), 2)
    total_bp_eur = round(sum(r["bp_value_eur"] for r in enriched_lines), 2)
    hedged_ai_eur = round(sum(r["ai_total_eur"] for r in enriched_lines if r["is_hedged_fx"]), 2)
    hedged_bp_eur = round(sum(r["bp_value_eur"] for r in enriched_lines if r["is_hedged_fx"]), 2)

    return {
        **sub,
        "run": run,
        "lines": enriched_lines,
        "summary": {
            "total_ai_eur": total_ai_eur,
            "total_bp_eur": total_bp_eur,
            "total_delta_eur": round(total_bp_eur - total_ai_eur, 2),
            "hedged_ai_eur": hedged_ai_eur,
            "hedged_bp_eur": hedged_bp_eur,
            "hedged_delta_eur": round(hedged_bp_eur - hedged_ai_eur, 2),
            "edited_count": sum(1 for r in enriched_lines if r["is_edited"]),
            "total_count": len(enriched_lines),
        },
        "version_history": [
            {
                "submission_id": v["submission_id"],
                "version_no": v["version_no"],
                "status": v["status"],
                "submitted_at": v.get("submitted_at"),
                "reviewed_by": v.get("reviewed_by"),
                "review_comment": v.get("review_comment"),
                "is_current": v["is_current"],
            }
            for v in versions
        ],
        "approval": approval,
        "reporting_currency": reporting.reporting,
    }
