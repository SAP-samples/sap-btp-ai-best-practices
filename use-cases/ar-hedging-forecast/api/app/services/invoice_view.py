"""Invoice-posting view: next-month invoice postings, AI vs BP vs actual.

Treasury hedges two exposures:

* settlement exposure (hedged to value date next month): cash that settles next month.
  The app's headline forecast and its bank actuals (FEBEP) belong to this exposure.
* open item exposure (hedged to value date next month + 1), which includes the BP's own
  estimate of the invoices expected to post next month.

This module builds the series for the second exposure, one point per closed or open cycle:

* ``ai_forecast``: AI invoices issued in the target month (layers B + C before the
  invoice-to-cash step), stored per line as ``AI_INVOICES_DC``;
* ``bp_forecast``: the BP's expected invoice postings. For closed cycles it is the historical value
  (``BP_HIST_EXPECTED_INV_DC``); for the open cycle it is the value the BP keeps or enters on
  the submission page (``ARCF_SUBMISSION_LINES.BP_INVOICES_DC``), passed as ``open_bp_by_ccy``;
* ``actual``: third-party invoices posted in the target month (``ACTUAL_INVOICES_DC``),
  hidden for the open cycle like the bank actuals.

The points use the same shape as the cash series (``TimeSeriesPoint`` in the UI), so the
effectiveness chart can draw them unchanged.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple


def _num(value: Any) -> Optional[float]:
    """Float or None."""
    return None if value is None else float(value)


def _bp_value(r: Dict[str, Any], cycle: str, open_bp_by_ccy: Optional[Dict[str, Optional[float]]]) -> Optional[float]:
    """BP expected invoice postings of one forecast line: the open submission's value for the open cycle, else the history.

    Args:
        r: horizon-1 forecast line.
        cycle: selected cycle.
        open_bp_by_ccy: currency -> BP_INVOICES_DC of the open cycle's current submission, or
            None when the selected cycle is not open.
    """
    if open_bp_by_ccy is not None and r["origin_cycle"] == cycle and r["currency"] in open_bp_by_ccy:
        return _num(open_bp_by_ccy[r["currency"]])
    return _num(r.get("bp_hist_expected_inv_dc"))


def currency_invoice_series(
    h1_rows: List[Dict[str, Any]],
    cycle: str,
    is_active_open: bool,
    open_bp_by_ccy: Optional[Dict[str, Optional[float]]] = None,
    reporting_rate: Optional[Callable[[Dict[str, Any]], Optional[float]]] = None,
) -> List[Dict[str, Any]]:
    """Invoice-posting series of one currency, in document currency.

    Args:
        h1_rows: latest horizon-1 forecast lines of the currency across cycles.
        cycle: selected cycle (YYYY-MM).
        is_active_open: True when the selected cycle is still open (its actual is hidden).
        open_bp_by_ccy: BP expected invoice postings of the open cycle per currency (from the current submission);
            None keeps the historical value for every cycle.
        reporting_rate: function giving, for one forecast line, the rate to the reporting currency;
            each point then carries it as ``fx_rate_to_reporting`` for the screen switch.

    Returns:
        Points sorted by target month; cycles without an AI invoice value are left out.
    """
    points = []
    for r in h1_rows:
        ai = _num(r.get("ai_invoices_dc"))
        if ai is None:
            continue
        hide_actual = is_active_open and r["origin_cycle"] >= cycle
        points.append(
            {
                "origin_cycle": r["origin_cycle"],
                "target_month": r["target_month"],
                "actual": None if hide_actual else _num(r.get("actual_invoices_dc")),
                "ai_forecast": round(ai, 2),
                "bp_forecast": _bp_value(r, cycle, open_bp_by_ccy),
                "fbl5n_baseline": None,
                "p10": None,
                "p90": None,
                "is_future": r["origin_cycle"] == cycle,
                "fx_rate_to_reporting": reporting_rate(r) if reporting_rate else None,
            }
        )
    return sorted(points, key=lambda p: p["target_month"])


def portfolio_invoice_series(
    h1_rows: List[Dict[str, Any]],
    cycle: str,
    is_active_open: bool,
    in_segment: Callable[[str], bool],
    open_bp_by_ccy: Optional[Dict[str, Optional[float]]] = None,
) -> List[Dict[str, Any]]:
    """Invoice-posting series summed in EUR over the currencies of the segment.

    A total is reported only when every currency of the segment has the value in that month,
    so a total never mixes complete and partial months (the BP invoice postings have no USD rows, for
    example, so the BP total stays empty when USD is in the segment).

    Args:
        h1_rows: latest horizon-1 forecast lines of all currencies across cycles.
        cycle: selected cycle.
        is_active_open: True when the selected cycle is still open.
        in_segment: currency filter of the selected segment.
        open_bp_by_ccy: BP expected invoice postings of the open cycle per currency (from the current submission);
            None keeps the historical value for every cycle.

    Returns:
        Points in EUR, sorted by target month.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in h1_rows:
        if in_segment(r["currency"]):
            groups.setdefault(r["target_month"], []).append(r)

    def _sum_eur(values: List[Tuple[Optional[float], float]]) -> Optional[float]:
        if any(v is None for v, _ in values):
            return None
        return round(sum(v * fx for v, fx in values), 2)

    def _total(rows: List[Dict[str, Any]], key: str) -> Optional[float]:
        return _sum_eur([(_num(r.get(key)), float(r["fx_rate_to_eur"])) for r in rows])

    def _bp_total(rows: List[Dict[str, Any]]) -> Optional[float]:
        return _sum_eur([(_bp_value(r, cycle, open_bp_by_ccy), float(r["fx_rate_to_eur"])) for r in rows])

    points = []
    for tm, rows in sorted(groups.items()):
        ai = _total(rows, "ai_invoices_dc")
        if ai is None:
            continue
        origin = rows[0]["origin_cycle"]
        hide_actual = is_active_open and origin >= cycle
        points.append(
            {
                "origin_cycle": origin,
                "target_month": tm,
                "actual": None if hide_actual else _total(rows, "actual_invoices_dc"),
                "ai_forecast": ai,
                "bp_forecast": _bp_total(rows),
                "fbl5n_baseline": None,
                "p10": None,
                "p90": None,
                "is_future": origin == cycle,
            }
        )
    return points
