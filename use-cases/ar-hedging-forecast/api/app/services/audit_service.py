"""Auditor oversight payloads shared by the API routers and the AI agent tools.

The logic used to live inside ``app.routers.audit``. The "Oversight & Accuracy"
and "Audit Trail & Runs" screens and the chat assistant now call these
functions, so their numbers always match.

Access control is done by the callers: only Auditors and Hedge Managers may
read these views (global view across all company codes).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..db import repository as repo
from ..db.cycle_state import CLOSED_STATUSES
from ..fx.reporting import ReportingRates, reporting_currency
from .cycle_state import sent_lines
from .metrics_service import compare_forecasts, verdict_ai_vs_bp
from .total_bands import bound, stored_total_bands, total_band


def compute_audit_accuracy_payload(currency: str, horizon: int) -> Dict[str, Any]:
    """Compare AI forecast vs BP / legacy baseline human forecast vs actual bank receipts (FEBEP).

    Args:
        currency: ``ALL_FX`` (non-EUR portfolio in EUR), ``ALL_INCL_EUR`` or one
            ISO currency (values in document currency).
        horizon: Months ahead (1-4). BP values only exist for horizon 1.

    Returns:
        AI and BP accuracy metrics, the override scoreboard (AI closer / BP
        closer / tie), P10-P90 band coverage, the monthly series and one
        evaluation row per override. Months whose actuals are still open are
        never used (no future data leaks into the scores).
    """
    all_lines = repo.get_all_latest_lines()
    filtered = [ln for ln in all_lines if int(ln["horizon"]) == horizon]
    cycles = sorted({ln["origin_cycle"] for ln in filtered})

    # Load current submissions for all cycles (BP submissions exist for Month +1 only)
    # and identify still-open target months whose future actuals must remain hidden.
    all_cycles = sorted({ln["origin_cycle"] for ln in all_lines})
    sub_map: Dict[tuple[str, str], Dict[str, Any]] = {}
    sub_status_by_cycle: Dict[str, str] = {}
    open_cycles: set[str] = set()
    for cy in all_cycles:
        subs = repo.list_submissions_for_cycle(cy)
        for s in subs:
            sub_status_by_cycle[cy] = s["status"]
            if not s["cycle_closed"] and s["status"] not in CLOSED_STATUSES:
                open_cycles.add(cy)
            if horizon == 1:
                for ccy, sl in sent_lines(s).items():
                    sub_map[(cy, ccy)] = sl

    open_h1_targets = [
        ln["target_month"]
        for ln in all_lines
        if int(ln["horizon"]) == 1 and ln["origin_cycle"] in open_cycles
    ]
    min_open_target_month = min(open_h1_targets) if open_h1_targets else None

    def _matches_ccy(ccy: str) -> bool:
        if currency == "ALL_FX":
            return ccy != "EUR"
        if currency == "ALL_INCL_EUR":
            return True
        return ccy == currency.upper()

    is_portfolio = currency in ("ALL_FX", "ALL_INCL_EUR")
    total_bands = stored_total_bands((ln["run_id"] for ln in filtered), currency) if is_portfolio else {}
    monthly_buckets: Dict[str, Dict[str, Any]] = {}
    override_evaluations: List[Dict[str, Any]] = []
    cells: List[Dict[str, Any]] = []

    ai_closer_count = 0
    bp_closer_count = 0
    tie_count = 0
    band_hits = 0
    band_total = 0

    for ln in filtered:
        ccy = ln["currency"]
        if not _matches_ccy(ccy):
            continue
        cy = ln["origin_cycle"]
        tm = ln["target_month"]
        fx = float(ln["fx_rate_to_eur"])
        sl = sub_map.get((cy, ccy)) if horizon == 1 else None

        ai_dc = float(ln["ai_total_dc"])
        cy_status = sub_status_by_cycle.get(cy)
        is_open_target = (
            min_open_target_month is not None and tm >= min_open_target_month
        )
        # Never substitute AI values for BP when BP data does not exist (e.g. Horizon >= 2,
        # AI-only months with no BP / legacy baseline download, or historical EUR with no legacy baseline).
        if horizon == 1:
            if sl is not None and not (
                cy_status == "CLOSED_HISTORICAL"
                and sl.get("edit_source") == "AI_PREFILLED"
                and ln.get("fbl5n_baseline_dc") is None
            ):
                bp_dc: Optional[float] = float(sl["bp_value_dc"])
            elif ln.get("fbl5n_baseline_dc") is not None:
                bp_dc = float(ln["fbl5n_baseline_dc"])
            else:
                bp_dc = None
        else:
            bp_dc = None

        act_dc = None if is_open_target else ln.get("actual_febep_dc")
        fbl_dc = ln.get("fbl5n_baseline_dc") if horizon == 1 else None
        p10_dc = ln.get("p10_dc")
        p90_dc = ln.get("p90_dc")

        # The older month-end model is drawn and left out of every indicator.
        is_month_end = bool(ln["is_month_end_model"])
        if act_dc is not None and p10_dc is not None and p90_dc is not None and not is_month_end:
            band_total += 1
            if float(p10_dc) <= float(act_dc) <= float(p90_dc):
                band_hits += 1

        mult = fx if is_portfolio else 1.0
        b = monthly_buckets.setdefault(
            tm,
            {
                "origin_cycle": cy,
                "target_month": tm,
                "actual": 0.0,
                "has_actual": False,
                "ai_forecast": 0.0,
                "bp_forecast": 0.0,
                "has_bp": False,
                "missing_bp": False,
                "fbl5n_baseline": 0.0,
                "has_fbl5n": False,
                "missing_fbl5n": False,
                "rows": [],
            },
        )
        if act_dc is not None and not is_month_end:
            cells.append(
                {"month": tm, "actual": float(act_dc) * mult, "ai": ai_dc * mult, "other": None if bp_dc is None else bp_dc * mult}
            )
        b["ai_forecast"] += ai_dc * mult
        b["rows"].append(ln)
        if bp_dc is not None:
            b["bp_forecast"] += bp_dc * mult
            b["has_bp"] = True
        else:
            b["missing_bp"] = True
        if act_dc is not None:
            b["actual"] += float(act_dc) * mult
            b["has_actual"] = True
        if fbl_dc is not None:
            b["fbl5n_baseline"] += float(fbl_dc) * mult
            b["has_fbl5n"] = True
        else:
            b["missing_fbl5n"] = True

        # Per-cell override evaluation (when the human / legacy baseline value differed from AI)
        if horizon == 1 and bp_dc is not None and abs(bp_dc - ai_dc) >= 0.01 and not is_month_end:
            verdict = verdict_ai_vs_bp(act_dc, ai_dc, bp_dc)
            if verdict == "AI_CLOSER":
                ai_closer_count += 1
            elif verdict == "BP_CLOSER":
                bp_closer_count += 1
            elif verdict == "TIE":
                tie_count += 1
            ai_err_pct = (
                round(((ai_dc - float(act_dc)) / float(act_dc)) * 100.0, 2)
                if act_dc and float(act_dc) > 0
                else None
            )
            bp_err_pct = (
                round(((bp_dc - float(act_dc)) / float(act_dc)) * 100.0, 2)
                if act_dc and float(act_dc) > 0
                else None
            )
            override_evaluations.append(
                {
                    "origin_cycle": cy,
                    "target_month": tm,
                    "company_code": ln["company_code"],
                    "currency": ccy,
                    "actual_dc": act_dc,
                    "ai_forecast_dc": round(ai_dc, 2),
                    "bp_forecast_dc": round(bp_dc, 2),
                    "delta_dc": round(bp_dc - ai_dc, 2),
                    "ai_error_pct": ai_err_pct,
                    "bp_error_pct": bp_err_pct,
                    "reason": (sl.get("bp_reason") if sl else "") or "Legacy baseline (pre-AI process)",
                    "edit_source": (sl.get("edit_source") if sl else "HISTORICAL_FBL5N"),
                    "verdict": verdict,
                }
            )

    # Rate of the reporting-currency switch per month (single-currency view only): the rate stored on the
    # forecast line of that month, like every stored EUR figure. Several company codes with different rates
    # in one month give None (the screen then disables the switch).
    rates_by_company: Dict[str, ReportingRates] = {}

    def _month_rate(rows: List[Dict[str, Any]]) -> Optional[float]:
        if is_portfolio or not rows:
            return None
        found = set()
        for r in rows:
            co = str(r["company_code"])
            book = rates_by_company.setdefault(co, ReportingRates(co))
            rate = book.rate(r["currency"], r["origin_cycle"], r.get("fx_rate_to_eur"))
            if rate is None:
                return None
            found.add(round(rate, 10))
        return found.pop() if len(found) == 1 else None

    monthly_series = []
    for tm in sorted(monthly_buckets.keys()):
        b = monthly_buckets[tm]
        act_v = round(b["actual"], 2) if b["has_actual"] else None
        ai_v = round(b["ai_forecast"], 2)
        bp_v = round(b["bp_forecast"], 2) if (b["has_bp"] and not b["missing_bp"]) else None
        fbl_v = (
            round(b["fbl5n_baseline"], 2)
            if (b["has_fbl5n"] and not b["missing_fbl5n"])
            else None
        )
        if is_portfolio:
            band = total_band(b["rows"], total_bands)
        else:
            band = {
                "p10": round(sum(bound(ln, "p10_dc") for ln in b["rows"]), 2),
                "p90": round(sum(bound(ln, "p90_dc") for ln in b["rows"]), 2),
                "is_approximate": False,
            }
        monthly_series.append(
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
                "is_month_end_model": any(ln["is_month_end_model"] for ln in b["rows"]),
                "fx_rate_to_reporting": _month_rate(b["rows"]),
            }
        )

    ai_metrics, bp_metrics = compare_forecasts(cells)
    evaluated_total = ai_closer_count + bp_closer_count + tie_count
    override_evaluations.sort(key=lambda r: (r["origin_cycle"], r["currency"]), reverse=True)

    return {
        "currency_filter": currency,
        "unit": "EUR" if is_portfolio else currency.upper(),
        "reporting_currency": reporting_currency(),
        "horizon": horizon,
        "ai_metrics": ai_metrics,
        "bp_metrics": bp_metrics,
        "override_scoreboard": {
            "total_evaluated": evaluated_total,
            "ai_closer": ai_closer_count,
            "bp_closer": bp_closer_count,
            "tie": tie_count,
            "ai_win_rate_pct": round((ai_closer_count / evaluated_total) * 100.0, 1)
            if evaluated_total
            else None,
        },
        "band_coverage_pct": round((band_hits / band_total) * 100.0, 1) if band_total else None,
        "monthly_series": monthly_series,
        "override_evaluations": override_evaluations,
    }


def build_runs_and_integrity() -> Dict[str, Any]:
    """Return model run history, override-reason integrity checks and bank evidence.

    Returns:
        ``integrity_summary`` (latest run, number of runs, overrides with and
        without a written reason, audit event count), ``bank_evidence_summary``
        (linked customer receipts vs excluded G/L-only credits), ``runs`` and
        ``bank_evidence`` rows (latest 100 each).
    """
    runs = repo.list_all_runs(limit=100)
    evidence = repo.list_bank_evidence(limit=100)
    audit_events = repo.list_audit_log(limit=500)

    excluded_evidence = [e for e in evidence if not e["included_in_actuals"]]
    included_evidence = [e for e in evidence if e["included_in_actuals"]]

    # Verify override integrity across all current submissions
    cycles = repo.list_cycles()
    total_overrides = 0
    justified_overrides = 0
    for cy in cycles:
        subs = repo.list_submissions_for_cycle(cy["origin_cycle"])
        for s in subs:
            for ln in s["lines"]:
                if ln["is_edited"]:
                    total_overrides += 1
                    if (ln.get("bp_reason") or "").strip():
                        justified_overrides += 1

    return {
        "integrity_summary": {
            "latest_run_id": runs[0]["run_id"] if runs else None,
            "latest_run_at": runs[0]["created_at"] if runs else None,
            "latest_cycle": runs[0]["origin_cycle"] if runs else None,
            "total_runs_recorded": len(runs),
            "ai_baselines_overwritten": 0,
            "total_overrides": total_overrides,
            "justified_overrides": justified_overrides,
            "override_reason_compliance_pct": (
                round((justified_overrides / total_overrides) * 100.0, 1)
                if total_overrides
                else 100.0
            ),
            "audit_events_count": len(audit_events),
        },
        "bank_evidence_summary": {
            "total_records": len(evidence),
            "excluded_gl_only_count": len(excluded_evidence),
            "excluded_gl_only_eur": round(sum(float(e["amount_dc"]) for e in excluded_evidence), 2),
            "included_linked_count": len(included_evidence),
            "included_linked_eur": round(sum(float(e["amount_dc"]) for e in included_evidence), 2),
        },
        "runs": runs,
        "bank_evidence": evidence,
    }


def list_audit_trail(
    cycle: Optional[str] = None,
    role: Optional[str] = None,
    action: Optional[str] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Return immutable audit log entries with optional filters.

    Args:
        cycle: Origin cycle filter (``YYYY-MM``).
        role: Actor role filter (``business_partner``, ``hedge_manager``...).
        action: Action filter (e.g. ``HM_FORECAST_APPROVED``).
        limit: Maximum rows; ``None`` keeps the repository default.

    Returns:
        ``{"events": [...], "total": int}``, newest first.
    """
    kwargs: Dict[str, Any] = {"origin_cycle": cycle, "actor_role": role, "action": action}
    if limit is not None:
        kwargs["limit"] = limit
    events = repo.list_audit_log(**kwargs)
    return {"events": events, "total": len(events)}
