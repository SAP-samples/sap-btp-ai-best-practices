"""Layer C history: invoices per sales organisation and the sales plan they are compared with.

Everything is read as SAP showed it at a cut-off date:
* an invoice counts when it was posted and entered by the cut-off, and counts 0 once its reversal
  was entered;
* a plan counts when its snapshot was published by the cut-off day.

The plan-to-invoice factor is learned from ``plan_vs_real``: the plan of month m as it stood during
month m (the snapshot published in that same month) against the invoices of month m. A sales
organisation with a plan and no invoice counts 0, so an organisation that does not invoice gets a
factor close to 0 instead of the average of the others.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .cohort_rules import layer_a_mask, original_invoices, reversal_dates_of
from .sales_org import normalize_sales_org

PLAN_VS_REAL_COLUMNS: List[str] = ["MONTH", "SALES_ORG", "PLAN_EUR", "REAL_EUR", "RATIO"]
FX_LOOKBACK_DAYS = 90


def history_amounts_at_cut(rows: pd.DataFrame, cutoff: pd.Timestamp) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Read past billing rows as SAP showed them at ``cutoff``.

    Args:
        rows: billing rows with GROSS_DC, GROSS_EUR, AMOUNT_DC, AMOUNT_EUR (final amounts),
            REV_KNOWN_DATE (entry of the reversal) and LATE_ENTRY_DATE (entry of a late invoice).
        cutoff: cut-off date.

    Returns:
        (known, amount in document currency, amount in EUR), aligned with ``rows``. A late invoice is
        not known before its entry; a reversal entered after the cut-off leaves the gross amount.
    """
    ts = pd.Timestamp(cutoff)
    late = pd.to_datetime(rows["LATE_ENTRY_DATE"], errors="coerce")
    rev = pd.to_datetime(rows["REV_KNOWN_DATE"], errors="coerce")
    not_yet_cancelled = rev.notna() & (rev > ts)
    return (
        late.isna() | (late <= ts),
        rows["GROSS_DC"].where(not_yet_cancelled, rows["AMOUNT_DC"]),
        rows["GROSS_EUR"].where(not_yet_cancelled, rows["AMOUNT_EUR"]),
    )


def invoice_frame(roots: pd.DataFrame, events: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Original invoices of the model period with their sales organisation and reversal date.

    Args:
        roots: ``ARCF_DP_INVOICE`` rows.
        events: payment events; the REVERSED ones give the reversal date.

    Returns:
        DataFrame [ROOT_INVOICE_KEY, WAERS, AMOUNT_DC, AMOUNT_EUR, BUDAT, CPUDT,
        REVERSAL_KNOWN_DATE, SALES_ORG].
    """
    r = original_invoices(roots)
    keys = r["ROOT_INVOICE_KEY"].astype(str)
    return pd.DataFrame(
        {
            "ROOT_INVOICE_KEY": keys.to_numpy(),
            "WAERS": r["WAERS"].astype(str).str.strip().str.upper().to_numpy(),
            "AMOUNT_DC": pd.to_numeric(r["WRBTR"], errors="coerce").fillna(0.0).to_numpy(),
            "AMOUNT_EUR": pd.to_numeric(r["DMBTR"], errors="coerce").fillna(0.0).to_numpy(),
            "BUDAT": pd.to_datetime(r["BUDAT"], errors="coerce").to_numpy(),
            "CPUDT": pd.to_datetime(r["CPUDT"], errors="coerce").to_numpy(),
            "REVERSAL_KNOWN_DATE": reversal_dates_of(keys, events).to_numpy(),
            "SALES_ORG": normalize_sales_org(r["SALES_ORG"]).to_numpy(),
        }
    )


def known_invoices(inv: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Invoices posted and entered by ``cutoff``; the ones with a known reversal count 0.

    Args:
        inv: output of ``invoice_frame``.
        cutoff: cut-off date.

    Returns:
        Copy of the known rows.
    """
    ts = pd.Timestamp(cutoff)
    known = inv[layer_a_mask(inv["BUDAT"], inv["CPUDT"], ts)].copy()
    reversed_known = known["REVERSAL_KNOWN_DATE"].notna() & (known["REVERSAL_KNOWN_DATE"] <= ts)
    known.loc[reversed_known, ["AMOUNT_DC", "AMOUNT_EUR"]] = 0.0
    return known


def billed_by_org_month(inv: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Invoiced EUR per sales organisation and posting month, as known at ``cutoff``.

    Args:
        inv: output of ``invoice_frame``.
        cutoff: cut-off date.

    Returns:
        DataFrame [SALES_ORG, MONTH, BILLED_EUR] with MONTH as ``YYYY-MM``.
    """
    known = known_invoices(inv, cutoff)
    known["MONTH"] = known["BUDAT"].dt.strftime("%Y-%m")
    out = known.groupby(["SALES_ORG", "MONTH"], as_index=False)["AMOUNT_EUR"].sum()
    return out.rename(columns={"AMOUNT_EUR": "BILLED_EUR"})


def fx_eur_per_dc(inv: pd.DataFrame, cutoff: pd.Timestamp, lookback_days: int = FX_LOOKBACK_DAYS) -> Dict[str, float]:
    """EUR per unit of invoice currency implied by the invoices known at ``cutoff``.

    Args:
        inv: output of ``invoice_frame``.
        cutoff: cut-off date.
        lookback_days: recent window that wins over the whole history when it has invoices.

    Returns:
        {currency: EUR per unit}; EUR is 1.0.
    """
    ts = pd.Timestamp(cutoff)
    known = inv[layer_a_mask(inv["BUDAT"], inv["CPUDT"], ts)]
    recent = known[known["BUDAT"] >= ts - pd.Timedelta(days=int(lookback_days))]
    rates: Dict[str, float] = {}
    for source in (known, recent):
        for ccy, row in source.groupby("WAERS")[["AMOUNT_EUR", "AMOUNT_DC"]].sum().iterrows():
            if row["AMOUNT_DC"] > 0:
                rates[str(ccy)] = float(row["AMOUNT_EUR"] / row["AMOUNT_DC"])
    rates["EUR"] = 1.0
    return rates


def plan_by_org(plan: pd.DataFrame) -> pd.DataFrame:
    """Plan value per snapshot, version, month and sales organisation.

    Args:
        plan: ``ARCF_DP_DEMAND_PLAN`` rows (values in the company currency).

    Returns:
        DataFrame [SNAPSHOT_DATE, PLAN_VERSION, TARGET_MONTH, SALES_ORG, PLAN_EUR] with dates as text.

    Raises:
        ValueError: when the plan holds more than one currency.
    """
    cols = ["SNAPSHOT_DATE", "PLAN_VERSION", "TARGET_MONTH", "SALES_ORG"]
    if plan.empty:
        return pd.DataFrame(columns=[*cols, "PLAN_EUR"])
    currencies = sorted(set(plan["CURRENCY"].dropna().astype(str).str.strip().str.upper()) - {""})
    if len(currencies) > 1:
        raise ValueError(f"The sales plan holds several currencies {currencies}; convert it to one before loading it.")
    p = pd.DataFrame(
        {
            "SNAPSHOT_DATE": pd.to_datetime(plan["SNAPSHOT_DATE"]).dt.strftime("%Y-%m-%d"),
            "PLAN_VERSION": plan["PLAN_VERSION"].astype(str).str.strip(),
            "TARGET_MONTH": plan["TARGET_MONTH"].astype(str).str[:7],
            "SALES_ORG": normalize_sales_org(plan["SALES_ORG"]),
            "PLAN_EUR": pd.to_numeric(plan["PLAN_EUR"], errors="coerce").fillna(0.0),
        }
    )
    return p.groupby(cols, as_index=False)["PLAN_EUR"].sum()


def select_snapshot(plan_org: pd.DataFrame, cutoff: pd.Timestamp, month: str, version: str) -> Optional[str]:
    """Latest snapshot of ``version`` published by the cut-off day that covers ``month``.

    Args:
        plan_org: output of ``plan_by_org``.
        cutoff: cut-off date; a snapshot of that same day counts as known.
        month: target month ``YYYY-MM``.
        version: plan version.

    Returns:
        Snapshot date ``YYYY-MM-DD``, or None. A snapshot whose plan is all 0 is used: the plan is 0.
    """
    sub = plan_org[
        (plan_org["PLAN_VERSION"] == str(version))
        & (plan_org["SNAPSHOT_DATE"] <= pd.Timestamp(cutoff).strftime("%Y-%m-%d"))
        & (plan_org["TARGET_MONTH"] == month)
    ]
    return None if sub.empty else str(sub["SNAPSHOT_DATE"].max())


def plan_role(plan_org: pd.DataFrame, cutoff: pd.Timestamp, cycle_month: str, version: str) -> Tuple[str, Optional[str]]:
    """How fresh the sales plan is at the cut-off.

    Args:
        plan_org: output of ``plan_by_org``.
        cutoff: cut-off date.
        cycle_month: cycle month ``YYYY-MM``.
        version: plan version.

    Returns:
        (role, snapshot date): HEADLINE when the newest snapshot is of the cut-off month, FLAGGED
        when it is older, BACKFILL when there is none.
    """
    snapshot = select_snapshot(plan_org, cutoff, cycle_month, version)
    if snapshot is None:
        return "BACKFILL", None
    return ("HEADLINE" if snapshot[:7] == cycle_month else "FLAGGED"), snapshot


def own_month_plan(plan_org: pd.DataFrame, version: str) -> pd.DataFrame:
    """Plan of each month taken from the snapshot published in that same month.

    A month without a snapshot of its own does not appear: an older snapshot would describe
    another planning round, and the factor would be learned from a mix of both.

    Args:
        plan_org: output of ``plan_by_org``.
        version: plan version.

    Returns:
        DataFrame [MONTH, SALES_ORG, PLAN_EUR, SNAPSHOT_DATE], latest own-month snapshot per month.
    """
    p = plan_org[
        (plan_org["PLAN_VERSION"] == str(version)) & (plan_org["SNAPSHOT_DATE"].str[:7] == plan_org["TARGET_MONTH"])
    ]
    if p.empty:
        return pd.DataFrame(columns=["MONTH", "SALES_ORG", "PLAN_EUR", "SNAPSHOT_DATE"])
    p = p[p["SNAPSHOT_DATE"] == p.groupby("TARGET_MONTH")["SNAPSHOT_DATE"].transform("max")]
    p = p.rename(columns={"TARGET_MONTH": "MONTH"})
    return p[["MONTH", "SALES_ORG", "PLAN_EUR", "SNAPSHOT_DATE"]].reset_index(drop=True)


def plan_vs_real(own_plan: pd.DataFrame, inv: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Plan against invoices per sales organisation for the months complete at ``cutoff``.

    Args:
        own_plan: output of ``own_month_plan``.
        inv: output of ``invoice_frame``.
        cutoff: cut-off date.

    Returns:
        DataFrame [MONTH, SALES_ORG, PLAN_EUR, REAL_EUR, RATIO]. A planned organisation without
        invoices has REAL_EUR = 0; invoices of organisations without plan are left out.
    """
    p = own_plan[own_plan["MONTH"] < pd.Timestamp(cutoff).strftime("%Y-%m")]
    if p.empty:
        return pd.DataFrame(columns=PLAN_VS_REAL_COLUMNS)
    real = billed_by_org_month(inv, cutoff).rename(columns={"BILLED_EUR": "REAL_EUR"})
    t = p[["MONTH", "SALES_ORG", "PLAN_EUR"]].merge(real, on=["MONTH", "SALES_ORG"], how="left")
    t["REAL_EUR"] = t["REAL_EUR"].fillna(0.0)
    t = t[t["PLAN_EUR"] > 0].copy()
    t["RATIO"] = t["REAL_EUR"] / t["PLAN_EUR"]
    return t.sort_values(["SALES_ORG", "MONTH"]).reset_index(drop=True)[PLAN_VS_REAL_COLUMNS]


def planned_orgs_without_invoices(plan_org: pd.DataFrame, inv: pd.DataFrame) -> List[str]:
    """Sales organisations that have a plan and do not appear in any invoice.

    Args:
        plan_org: output of ``plan_by_org``.
        inv: output of ``invoice_frame``.

    Returns:
        Sorted codes. Such an organisation gets a factor close to 0, which is right when it does
        not invoice and wrong when its code is written differently in the plan.
    """
    planned = set(plan_org.loc[plan_org["PLAN_EUR"] > 0, "SALES_ORG"])
    return sorted(planned - set(inv["SALES_ORG"].unique()))
