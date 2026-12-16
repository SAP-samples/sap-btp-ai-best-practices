"""How uncertain the AI invoice postings of a month are (layers B and C, before they turn into cash).

The cash uncertainty of future invoices (``cash_uncertainty``) multiplies each invoice block by its payment
share. The invoice postings forecast stops one step earlier: it is the amount invoiced in the target month
itself. So the same volume blocks are used here, with a factor of 1 in the issue month and 0 elsewhere:

* open sales orders (layer B): one block per original layer B line and issue month, without the part that
  belongs to organisations whose sales plan is active (``volume_uncertainty.build_layer_b_line_sd``);
* sales plan (layer C, plan active): one block per sales organisation and issue month, split over the
  currencies of the organisation (``volume_uncertainty.plan_billing_uncertainty_by_org``);
* recent average (layer C without plan, or rest of the cut-off month): one block per organisation, currency
  and issue month (``volume_uncertainty.c0_uncertainty_by_org``).

Blocks that move together are added up first; different blocks are combined in quadrature. The payment-share
uncertainty (``F_RATE``) does not exist here: invoices have no payment timing.

Example: EUR in month M has three layer B lines with deviations 40k, 30k and 0, and a plan block of 90k.
The invoice deviation is sqrt(40^2 + 30^2 + 90^2) = 103k, and the variance shares are B 24 %, plan 76 %.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import pandas as pd

from .cash_uncertainty import UNITS, Blocks, _add, _c0_blocks, _org_rows, _plan_blocks
from .model_f import as_month
from .uncertainty import quadrature
from .volume_uncertainty import PLAN_ACTIVE, PLAN_CAPPED, plan_active_keys

INV_PARTS: Tuple[str, ...] = ("VOL_B", "PLAN", "C0")
INV_SD_COLUMNS: List[str] = ["TARGET_MONTH", "H", "CCY"] + [
    f"INV_{part}_SD_{unit}" for part in (*INV_PARTS, "TOT") for unit in UNITS
]


class _IssueMonthShares:
    """Stand-in for the payment shares of ``cash_uncertainty``: an invoice counts fully in its issue month.

    ``cash_uncertainty._spread`` asks for (share, deviation) of a block for every target month. For invoice
    postings the answer is (1, 0) in the issue month and (0, 0) in any other month, so the block lands
    unchanged in the month it is invoiced.
    """

    def of_block(self, block: pd.DataFrame, ccy: str, issue: pd.Period, target: pd.Period) -> Tuple[float, float]:
        """Share and deviation of a block for one target month.

        Args:
            block: rows of the block (not used: the answer does not depend on the payers).
            ccy: currency (not used).
            issue: issue month of the invoices.
            target: month of the invoice postings forecast.

        Returns:
            (1.0, 0.0) when the target month is the issue month, otherwise (0.0, 0.0).
        """
        return (1.0, 0.0) if target == issue else (0.0, 0.0)


def _layer_b_invoice_blocks(b_line_sd: pd.DataFrame, months: Sequence[pd.Period]) -> Blocks:
    """Open-order volume uncertainty per issue month: one block per original layer B line.

    The pooled payers of one layer B line move together, so their deviations are added up before the
    lines are combined in quadrature (same rule as the cash version).

    Args:
        b_line_sd: ``volume_uncertainty.build_layer_b_line_sd`` output.
        months: months of the forecast.

    Returns:
        Blocks keyed by (issue month, currency).
    """
    out: Blocks = {}
    if b_line_sd.empty:
        return out
    bl = b_line_sd.assign(ISSUE_MONTH=as_month(b_line_sd["ISSUE_MONTH"]))
    bl = bl[bl["ISSUE_MONTH"].isin(set(months))]
    if bl.empty:
        return out
    for unit in UNITS:
        bl[f"SD_{unit}"] = pd.to_numeric(bl[f"IND_SD_{unit}"], errors="coerce").fillna(0.0).abs()
    grouped = bl.groupby(["ISSUE_MONTH", "WAERS", "LINE_B"], as_index=False)[["SD_DC", "SD_EUR"]].sum()
    for r in grouped.itertuples(index=False):
        _add(out, (r.ISSUE_MONTH, str(r.WAERS)), float(r.SD_DC), float(r.SD_EUR))
    return out


def propagate_invoice_uncertainty(
    *,
    cut_cycle: str,
    target_months: Sequence[pd.Period],
    b_line_sd: pd.DataFrame,
    c_rows: pd.DataFrame,
    b_org: pd.DataFrame,
    c0_sd: pd.DataFrame,
    plan_sd: pd.DataFrame,
    currencies: Sequence[str],
) -> pd.DataFrame:
    """Standard deviation of the AI invoice postings per currency and month, split by source.

    Args:
        cut_cycle: cycle month ``YYYY-MM``.
        target_months: months of the forecast.
        b_line_sd: ``volume_uncertainty.build_layer_b_line_sd`` output.
        c_rows: layer C rows before pooling (SALES_ORG, PAYER, WAERS, ISSUE_MONTH, AMOUNT_DC, AMOUNT_EUR).
        b_org: layer B per organisation (``layer_c.layer_b_by_org``).
        c0_sd: ``volume_uncertainty.c0_uncertainty_by_org`` output.
        plan_sd: ``volume_uncertainty.plan_billing_uncertainty_by_org`` output.
        currencies: currencies of the output.

    Returns:
        DataFrame ``INV_SD_COLUMNS``: one row per month and currency with the open-order volume (VOL_B),
        sales-plan (PLAN) and recent-average (C0) deviations and their quadrature total (TOT), in document
        currency and EUR. Cells without any block are 0.
    """
    months = sorted(target_months)
    shares = _IssueMonthShares()
    # _org_rows only needs the curve to name the model F line of each payer; the name is not used here.
    no_curve = pd.DataFrame(columns=["LINE", "WAERS", "ISSUE_MONTH"])
    c_norm = _org_rows(c_rows, ("AMOUNT_DC", "AMOUNT_EUR"), no_curve)
    b_norm = _org_rows(b_org, ("B_DC", "B_EUR"), no_curve)
    both = [f for f in (b_norm, c_norm) if not f.empty]

    vol_b = _layer_b_invoice_blocks(b_line_sd, months)
    plan: Blocks = {}
    _plan_blocks(plan, plan_sd, pd.concat(both, ignore_index=True) if both else c_norm, shares, months)
    c0: Blocks = {}
    planned = plan_active_keys(plan_sd, PLAN_ACTIVE) | plan_active_keys(plan_sd, PLAN_CAPPED)
    _c0_blocks(c0, c0_sd, planned, c_norm, shares, months)

    first = pd.Period(str(cut_cycle)[:7], "M").ordinal
    rows = []
    for month in months:
        for ccy in currencies:
            row = {"TARGET_MONTH": str(month), "H": month.ordinal - first, "CCY": ccy}
            for unit in UNITS:
                parts = [quadrature(b.get((month, ccy), {}).get(unit, [])) for b in (vol_b, plan, c0)]
                for name, value in zip(INV_PARTS, parts):
                    row[f"INV_{name}_SD_{unit}"] = value
                row[f"INV_TOT_SD_{unit}"] = quadrature(parts)
            rows.append(row)
    return pd.DataFrame(rows, columns=INV_SD_COLUMNS)
