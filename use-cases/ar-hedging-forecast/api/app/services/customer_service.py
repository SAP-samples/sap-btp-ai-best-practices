"""Customer-level views for the AI chat assistant: open items and payment behaviour.

Two sources are combined:
* ``ARCF_DRILLDOWN_ITEMS`` (app table): open amount, predicted next-month
  receipt and average payment delay of the top accounts per currency.
* ``ARCF_DP_INVOICE`` (derived AR invoice Data Product): cleared invoices.
  Payment behaviour is measured against the net due date (clearing date minus
  due date: negative = paid early, 0 = on the due date, positive = late), the
  same anchor the open-invoice forecast uses. "Days to pay" (clearing date minus
  posting date) is kept as a secondary figure: it mixes the payment terms with
  the customer's behaviour, so it is wider and less informative.

Customers are only identified by their account id here. The app holds
customer names (``ARCF_DP_CUSTOMER_MASTER``, from KNA1.NAME1) for display on
screen only; these assistant views never read them, so no name is sent to the
language model.
"""

from __future__ import annotations

from datetime import date, datetime
from statistics import median
from typing import Any, Dict, Iterable, List, Optional


def _to_date(value: Any) -> Optional[date]:
    """Parse a HANA/SQLite date value (date, datetime, ``YYYY-MM-DD`` or ``YYYYMMDD``)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        if len(text) >= 10 and text[4] == "-":
            return date.fromisoformat(text[:10])  # YYYY-MM-DD[ HH:MM:SS]
        if len(text) >= 8 and text[:8].isdigit():
            return datetime.strptime(text[:8], "%Y%m%d").date()  # SAP YYYYMMDD
    except ValueError:
        return None
    return None


def _percentile(values: List[float], pct: float) -> Optional[float]:
    """Return the nearest-rank percentile of a list (``None`` when empty)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(round(pct / 100.0 * len(ordered))) - 1))
    return ordered[rank]


def _weighted_median(values: List[float], weights: List[float]) -> Optional[float]:
    """Amount-weighted median (``None`` when empty or all weights are zero)."""
    pairs = sorted(zip(values, weights))
    total = sum(w for _, w in pairs)
    if not pairs or total <= 0:
        return None
    running = 0.0
    for value, weight in pairs:
        running += weight
        if running >= total / 2.0:
            return value
    return pairs[-1][0]


def summarize_payment_history(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize the payment behaviour of one customer from cleared invoices.

    Args:
        rows: Output of ``hana_sources.fetch_customer_payment_history``: ``currency``,
            ``posting_date``, ``clearing_date``, ``amount_dc`` and optionally ``due_date``
            (net due date) and ``document_date``.

    Returns:
        ``{"invoices": n, "measured_against": ..., "by_currency": [...], "by_clearing_month": [...]}``.

        Per currency, against the due date (when due dates are known):
        ``median_days_vs_due``, ``p10_days_vs_due``, ``p90_days_vs_due``,
        ``amount_weighted_median_days_vs_due``, ``paid_by_due_date_share_pct`` (count),
        ``paid_by_due_date_amount_share_pct`` (amount), ``avg_days_late_when_late`` and
        ``median_term_days`` (due date minus document date, i.e. the agreed terms).
        Secondary, from the posting date: ``median_days_to_pay``, ``avg_days_to_pay``,
        ``p90_days_to_pay``, ``amount_weighted_days_to_pay``.

        Per clearing month: invoices, paid amount, ``median_days_vs_due`` and
        ``median_days_to_pay``. Rows with unreadable posting or clearing dates are skipped.
    """
    by_ccy: Dict[str, Dict[str, Any]] = {}
    by_month: Dict[str, Dict[str, Any]] = {}
    total = 0
    for row in rows:
        posted = _to_date(row.get("posting_date"))
        cleared = _to_date(row.get("clearing_date"))
        if posted is None or cleared is None:
            continue
        due = _to_date(row.get("due_date"))
        doc = _to_date(row.get("document_date")) or posted
        days = (cleared - posted).days
        amount = abs(float(row.get("amount_dc") or 0.0))
        ccy = str(row.get("currency") or "").upper()
        total += 1

        bucket = by_ccy.setdefault(
            ccy,
            {"days": [], "weighted": 0.0, "amount": 0.0, "vs_due": [], "vs_due_w": [], "terms": [],
             "on_time": 0, "on_time_amount": 0.0, "due_amount": 0.0, "days_late": []},
        )
        bucket["days"].append(days)
        bucket["weighted"] += days * amount
        bucket["amount"] += amount

        month = cleared.strftime("%Y-%m")
        mb = by_month.setdefault(month, {"days": [], "vs_due": [], "amount": 0.0})
        mb["days"].append(days)
        mb["amount"] += amount

        if due is not None:
            vs_due = (cleared - due).days
            bucket["vs_due"].append(vs_due)
            bucket["vs_due_w"].append(amount)
            bucket["terms"].append((due - doc).days)
            bucket["due_amount"] += amount
            mb["vs_due"].append(vs_due)
            if vs_due <= 0:
                bucket["on_time"] += 1
                bucket["on_time_amount"] += amount
            else:
                bucket["days_late"].append(vs_due)

    currencies = []
    for ccy, b in sorted(by_ccy.items()):
        days = b["days"]
        vs_due = b["vs_due"]
        currencies.append(
            {
                "currency": ccy,
                "invoices": len(days),
                "invoices_with_due_date": len(vs_due),
                "paid_amount_dc": round(b["amount"], 2),
                "median_days_vs_due": median(vs_due) if vs_due else None,
                "p10_days_vs_due": _percentile(vs_due, 10),
                "p90_days_vs_due": _percentile(vs_due, 90),
                "amount_weighted_median_days_vs_due": _weighted_median(vs_due, b["vs_due_w"]),
                "paid_by_due_date_share_pct": round(b["on_time"] / len(vs_due) * 100.0, 1) if vs_due else None,
                "paid_by_due_date_amount_share_pct": (
                    round(b["on_time_amount"] / b["due_amount"] * 100.0, 1) if b["due_amount"] else None
                ),
                "avg_days_late_when_late": (
                    round(sum(b["days_late"]) / len(b["days_late"]), 1) if b["days_late"] else None
                ),
                "median_term_days": median(b["terms"]) if b["terms"] else None,
                "median_days_to_pay": median(days),
                "avg_days_to_pay": round(sum(days) / len(days), 1),
                "p90_days_to_pay": _percentile(days, 90),
                "amount_weighted_days_to_pay": round(b["weighted"] / b["amount"], 1) if b["amount"] else None,
            }
        )
    months = [
        {
            "clearing_month": m,
            "invoices": len(v["days"]),
            "paid_amount_dc": round(v["amount"], 2),
            "median_days_vs_due": median(v["vs_due"]) if v["vs_due"] else None,
            "median_days_to_pay": median(v["days"]),
        }
        for m, v in sorted(by_month.items())
    ]
    return {
        "invoices": total,
        "measured_against": (
            "net due date (clearing date minus due date; negative = early, positive = late); "
            "days to pay from the posting date is secondary"
        ),
        "by_currency": currencies,
        "by_clearing_month": months,
    }
