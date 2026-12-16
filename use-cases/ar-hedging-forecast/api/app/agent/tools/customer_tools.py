"""Customer (payer account) tools for the chat assistant.

Answers questions like "who are my biggest open customers in USD?",
"tell me about account X" or "does account X pay late?".

Customers are identified only by their account id (SAP payer number). The
customer names the app holds (``ARCF_DP_CUSTOMER_MASTER``) are for display on
screen only: these tools never return them, so no name reaches the language
model. All tools respect the caller's company-code scope through
``scoped_tool_company_code``.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, Literal, Optional

from langchain_core.tools import tool

from ...authz import scoped_tool_company_code
from ...db import repository as repo
from ...forecasting.hana_sources import fetch_customer_payment_history
from ...services.customer_service import summarize_payment_history
from ...services.errors import NotFoundError
from .common import READ_ALL, json_out, role_tool, round_or_none


def _account_row(item: Dict[str, Any]) -> Dict[str, Any]:
    """Compact one ``ARCF_DRILLDOWN_ITEMS`` row for the model."""
    return {
        "account_id": item["account_id"],
        "company_code": item.get("company_code"),
        "currency": item.get("currency"),
        "layer": item.get("layer"),
        "open_items": int(item["item_count"]),
        "open_amount_dc": round_or_none(item["open_amount_dc"]),
        "open_amount_eur": round_or_none(item["open_amount_eur"]),
        "predicted_next_month_receipt_dc": round_or_none(item["predicted_h1_dc"]),
        "avg_payment_delay_days": round_or_none(item.get("avg_payment_delay_days"), 1),
        "share_of_currency_open_ar_pct": round_or_none(item.get("share_of_layer_pct"), 1),
    }


def _resolve_run(cycle: str, company_code: Optional[str]) -> Dict[str, Any]:
    """Return the latest forecast run of the cycle within the caller's scope."""
    run = repo.get_latest_run(cycle, company_code)
    if not run:
        raise NotFoundError(f"Forecast cycle '{cycle}' not found")
    return run


@tool
@role_tool(READ_ALL)
def find_customers(
    cycle: str,
    currency: str,
    company_code: Optional[str] = None,
    sort_by: Literal["open_amount", "payment_delay"] = "open_amount",
    limit: int = 10,
) -> str:
    """List the top open-invoice customer accounts of one currency in one cycle, sorted by open amount or by average payment delay. Only the largest accounts per currency are stored, so this is a top list, not every customer."""
    company_code = scoped_tool_company_code(company_code)
    run = _resolve_run(cycle, company_code)
    items = repo.get_drilldown_items(cycle, currency, run["company_code"])
    rows = [_account_row(it) for it in items]
    if sort_by == "payment_delay":
        rows.sort(key=lambda r: r["avg_payment_delay_days"] or 0.0, reverse=True)
    else:
        rows.sort(key=lambda r: r["open_amount_dc"] or 0.0, reverse=True)
    limit = max(1, min(int(limit), 25))
    return json_out(
        {
            "cycle": cycle,
            "company_code": run["company_code"],
            "currency": currency.upper(),
            "accounts_stored": len(rows),
            "sorted_by": sort_by,
            "accounts": rows[:limit],
        }
    )


@tool
@role_tool(READ_ALL)
def get_customer_profile(
    cycle: str,
    account_id: str,
    company_code: Optional[str] = None,
) -> str:
    """Return what the forecast knows about one customer account in one cycle: open items, open amount, predicted next-month receipt, average payment delay and share of the currency's open receivables, per currency."""
    company_code = scoped_tool_company_code(company_code)
    run = _resolve_run(cycle, company_code)
    items = repo.get_drilldown_items_for_account(cycle, account_id, run["company_code"])
    if not items:
        return json_out(
            {
                "cycle": cycle,
                "company_code": run["company_code"],
                "account_id": account_id,
                "found": False,
                "note": (
                    "This account is not among the largest open-invoice accounts stored for this "
                    "cycle. Try get_customer_payment_history for its payment behaviour."
                ),
            }
        )
    rows = [_account_row(it) for it in items]
    return json_out(
        {
            "cycle": cycle,
            "company_code": run["company_code"],
            "account_id": account_id,
            "found": True,
            "total_open_amount_eur": round(sum(r["open_amount_eur"] or 0.0 for r in rows), 2),
            "by_currency": rows,
        }
    )


@tool
@role_tool(READ_ALL)
def get_customer_payment_history(
    cycle: str,
    account_id: str,
    company_code: Optional[str] = None,
    months: int = 12,
) -> str:
    """Measure how one customer account actually paid in the past: invoices cleared in the last N months before the cycle cut-off date. Main figures are measured against each invoice's net due date (payment terms): median / P10 / P90 days versus due date (negative = early, positive = late), share of invoices and of amount paid by the due date, average days late when late, and the typical agreed term in days. Days to pay from the posting date is a secondary figure. Includes a monthly trend. Explain behaviour relative to the due date first."""
    company_code = scoped_tool_company_code(company_code)
    run = _resolve_run(cycle, company_code)
    months = max(1, min(int(months), 36))
    # Stop at the cut-off of the cycle: receipts after it are still "future"
    # for an open cycle and must not leak into the analysis.
    cutoff = date.fromisoformat(str(run["cutoff_date"])[:10])
    start = cutoff - timedelta(days=round(months * 30.44))
    rows = fetch_customer_payment_history(
        company_code=run["company_code"],
        account_id=account_id.strip(),
        cleared_from=start.isoformat(),
        cleared_to=cutoff.isoformat(),
    )
    summary = summarize_payment_history(rows)
    return json_out(
        {
            "cycle": cycle,
            "company_code": run["company_code"],
            "account_id": account_id,
            "cleared_from": start.isoformat(),
            "cleared_to": cutoff.isoformat(),
            **summary,
            **(
                {"note": "No cleared invoices found for this account in the period (or the source AR table is not available)."}
                if summary["invoices"] == 0
                else {}
            ),
        }
    )
