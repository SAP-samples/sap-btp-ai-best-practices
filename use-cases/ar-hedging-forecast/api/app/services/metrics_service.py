"""Accuracy, bias, asymmetric cost, and AI-vs-BP oversight metrics."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def compute_accuracy_summary(
    pairs: Iterable[Tuple[float, float]],
) -> Dict[str, Any]:
    """Compute WAPE, signed bias, asymmetric cost (k=2), and >+10% over-hedging count.

    Each pair is ``(actual, forecast)``.
    """
    valid = [
        (float(a), float(f))
        for a, f in pairs
        if a is not None and f is not None and float(a) > 0
    ]
    if not valid:
        return {
            "n_months": 0,
            "actual_total": 0.0,
            "forecast_total": 0.0,
            "wape_pct": None,
            "bias_pct": None,
            "asym_cost": None,
            "months_over_10pct": 0,
            "max_excess_pct": 0.0,
            "accuracy_band": "neutral",
        }

    act_sum = sum(a for a, _ in valid)
    fc_sum = sum(f for _, f in valid)
    abs_err = sum(abs(f - a) for a, f in valid)
    asym_err = sum((2.0 * (f - a) if f > a else (a - f)) for a, f in valid)
    over_10 = sum(1 for a, f in valid if f > 1.10 * a)
    max_ex = max(((f - a) / a) * 100.0 for a, f in valid)

    wape_pct = round((abs_err / act_sum) * 100.0, 2) if act_sum > 0 else None
    bias_pct = round(((fc_sum - act_sum) / act_sum) * 100.0, 2) if act_sum > 0 else None
    asym_cost = round(asym_err / act_sum, 4) if act_sum > 0 else None

    return {
        "n_months": len(valid),
        "actual_total": round(act_sum, 2),
        "forecast_total": round(fc_sum, 2),
        "wape_pct": wape_pct,
        "bias_pct": bias_pct,
        "asym_cost": asym_cost,
        "months_over_10pct": over_10,
        "max_excess_pct": round(max(0.0, max_ex), 2),
        "accuracy_band": accuracy_band(wape_pct),
    }


def accuracy_band(wape_pct: Optional[float]) -> str:
    """Traffic light of an error: ``good`` up to 15 %, ``watch`` up to 25 %, ``poor`` above, ``neutral`` without data."""
    if wape_pct is None:
        return "neutral"
    return "good" if wape_pct <= 15.0 else ("watch" if wape_pct <= 25.0 else "poor")


def _cell_errors(cells: Sequence[Dict[str, Any]], forecast: str) -> Dict[str, Any]:
    """Errors of one forecast over month x currency cells, without netting the currencies.

    Args:
        cells: rows with ``actual`` and the forecast column.
        forecast: name of the forecast column.

    Returns:
        ``wape_by_currency_pct`` (sum of the absolute errors over the sum of the receipts),
        ``asym_cost_by_currency`` (too much cash counts double) and ``accuracy_band_by_currency``.
    """
    pairs = [(float(c["actual"]), float(c[forecast])) for c in cells]
    total = sum(a for a, _ in pairs)
    if total <= 0:
        return {"wape_by_currency_pct": None, "asym_cost_by_currency": None, "accuracy_band_by_currency": "neutral"}
    wape = round(sum(abs(f - a) for a, f in pairs) / total * 100.0, 2)
    cost = round(sum(2.0 * (f - a) if f > a else a - f for a, f in pairs) / total, 4)
    return {"wape_by_currency_pct": wape, "asym_cost_by_currency": cost, "accuracy_band_by_currency": accuracy_band(wape)}


def compare_forecasts(cells: Iterable[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Errors of the AI and of another forecast over the same months.

    Two errors are reported. Netted: the currencies of a month are added up first, so a currency that is too
    high hides one that is too low. By currency: every currency counts its own error, which is what a hedge
    per currency sees.

    Args:
        cells: one row per month and currency with ``month``, ``actual``, ``ai`` and ``other`` (same unit for
            all the rows; None where there is no value).

    Returns:
        (errors of the AI, errors of the other forecast): the fields of ``compute_accuracy_summary`` plus
        ``matched_months`` and the fields of ``_cell_errors``. A month counts when all its currencies have the
        receipt and both forecasts. When no month has the other forecast, the AI is measured on all the closed
        months, ``matched_months`` is 0 and the other forecast has no errors.
    """
    months: Dict[str, List[Dict[str, Any]]] = {}
    for c in cells:
        months.setdefault(str(c["month"]), []).append(c)
    closed = {m: rows for m, rows in months.items() if all(r["actual"] is not None and r["ai"] is not None for r in rows)}
    matched = {m: rows for m, rows in closed.items() if all(r["other"] is not None for r in rows)}

    def errors(used: Dict[str, List[Dict[str, Any]]], forecast: str) -> Dict[str, Any]:
        netted = [(sum(float(r["actual"]) for r in used[m]), sum(float(r[forecast]) for r in used[m])) for m in sorted(used)]
        return {
            **compute_accuracy_summary(netted),
            "matched_months": len(matched),
            **_cell_errors([r for m in sorted(used) for r in used[m]], forecast),
        }

    return errors(matched or closed, "ai"), errors(matched, "other")


def verdict_ai_vs_bp(actual: Optional[float], ai_fc: float, bp_fc: float) -> str:
    """Return whether AI or BP adjustment was closer to actual bank receipts."""
    if actual is None or actual <= 0:
        return "PENDING_ACTUAL"
    ai_err = abs(ai_fc - actual)
    bp_err = abs(bp_fc - actual)
    if abs(ai_err - bp_err) <= max(actual * 0.005, 1.0):
        return "TIE"
    return "AI_CLOSER" if ai_err < bp_err else "BP_CLOSER"
