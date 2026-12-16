"""Automatic FI/bank reconciliation and data quality controls."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import EtlConfig
from .invoices import RESIDUAL_BSCHL, created_by_payment_clearing

BANK_SOURCES = ("DIRECT", "INDIRECT", "CHAIN")
CHAIN_FIELDS = ["REBZG", "ZUONR", "XBLNR"]
CLEARING_FIELDS = ["AUGBL", "AUGGJ"]
CONTROL_FIELD_MIN_FILL = 0.5
CROSS_CURRENCY_MAX_SHARE = 0.01
CASH_DEFICIT_WARNING_SHARE = 0.05


@dataclass
class ControlResult:
    """Outcome of one FI/bank ETL control check."""

    name: str
    passed: bool
    summary: str
    details: dict[str, pd.DataFrame] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _clusters(pairs: pd.DataFrame) -> pd.Series:
    """Connected components of the event x bank-line bipartite graph."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e, ln in zip(pairs["EVENT_ID"], pairs["LINE_ID"]):
        a, b = find(("E", e)), find(("L", ln))
        if a != b:
            parent[a] = b
    events = pairs["EVENT_ID"].drop_duplicates()
    roots = [find(("E", e)) for e in events]
    codes = pd.Series(roots).astype("category").cat.codes.to_numpy()
    return pd.Series(codes, index=events.to_numpy())


def reconciliation_clusters(events: pd.DataFrame, links: pd.DataFrame, invoices: pd.DataFrame) -> pd.DataFrame:
    """Booked cash vs bank line amount per connected cluster."""
    cols = ["CLUSTER", "MONTH", "KWAER", "COMPARABLE", "BOOKED", "BANK", "GAP", "N_EVENTS", "N_LINES", "TOP_INVOICES", "CURRENCY_PAIRS"]
    if events.empty or links.empty or invoices.empty:
        return pd.DataFrame(columns=cols)

    bank_dated = events["LABEL_SOURCE"].isin(BANK_SOURCES) if "LABEL_SOURCE" in events else True
    ev = events[events["EVENT_TYPE"].isin(["FULL", "PARTIAL"]) & bank_dated].reset_index(drop=True)
    if ev.empty:
        return pd.DataFrame(columns=cols)

    ev = ev.assign(
        EVENT_ID=ev.index,
        WAERS=ev["ROOT_INVOICE_KEY"].map(invoices.drop_duplicates("ITEM_KEY").set_index("ITEM_KEY")["WAERS"]),
    )
    lk = links.assign(LINE_ID=links["KUKEY"].astype(str) + "|" + links["ESNUM"].astype(str))
    pairs = ev[["EVENT_ID", "ITEM_KEY"]].merge(lk[["ITEM_KEY", "LINE_ID"]], on="ITEM_KEY").drop_duplicates(
        ["EVENT_ID", "LINE_ID"]
    )
    if pairs.empty:
        return pd.DataFrame(columns=cols)

    cl = _clusters(pairs)
    pairs["CLUSTER"] = pairs["EVENT_ID"].map(cl)
    ev = ev[ev["EVENT_ID"].isin(cl.index)].assign(CLUSTER=lambda x: x["EVENT_ID"].map(cl))
    lines = lk.drop_duplicates("LINE_ID").set_index("LINE_ID")[["VALUT", "KWBTR", "KWAER"]]
    ln = pairs.drop_duplicates("LINE_ID")[["LINE_ID", "CLUSTER"]].join(lines, on="LINE_ID")

    booked = ev.groupby("CLUSTER").agg(
        BOOKED=("PAID_AMOUNT_DC", "sum"),
        N_EVENTS=("EVENT_ID", "size"),
        INV_CCY=("WAERS", lambda s: frozenset(s.dropna())),
    )
    bank = ln.groupby("CLUSTER").agg(
        BANK=("KWBTR", "sum"),
        N_LINES=("LINE_ID", "size"),
        VALUT=("VALUT", "max"),
        LINE_CCY=("KWAER", lambda s: frozenset(s.dropna())),
    )
    out = booked.join(bank)
    out["COMPARABLE"] = [len(a) == 1 and a == b for a, b in zip(out["INV_CCY"], out["LINE_CCY"])]
    out["KWAER"] = ["/".join(sorted(b)) for b in out["LINE_CCY"]]
    out["CURRENCY_PAIRS"] = [
        "/".join(sorted(a)) + " -> " + "/".join(sorted(b))
        for a, b in zip(out["INV_CCY"], out["LINE_CCY"])
    ]
    out["MONTH"] = pd.to_datetime(out["VALUT"]).dt.to_period("M").astype(str)
    out["GAP"] = out["BOOKED"] - out["BANK"]
    top = (
        ev.sort_values("PAID_AMOUNT_DC", ascending=False)
        .groupby("CLUSTER")
        .apply(
            lambda g: ", ".join(
                f"{k} ({v:,.0f})" for k, v in zip(g["ROOT_INVOICE_KEY"].head(3), g["PAID_AMOUNT_DC"].head(3))
            ),
            include_groups=False,
        )
    )
    out["TOP_INVOICES"] = top
    return out.reset_index()[cols]


def cash_reconciliation(
    events: pd.DataFrame,
    links: pd.DataFrame,
    invoices: pd.DataFrame,
    tolerance: float,
    min_gap: float = 0.0,
) -> ControlResult:
    """Control 1: booked bank-dated cash vs bank statement lines per month and currency.

    Args:
        events: payment events.
        links: bank links.
        invoices: invoice items.
        tolerance: relative difference that fails a month.
        min_gap: smaller absolute differences never fail.

    Returns:
        Result with the tables ``months``, ``failed``, ``drivers`` (5 largest groups of payments and bank lines
        per failed month) and ``skipped`` (groups whose invoice and bank currencies differ).
    """
    cl = reconciliation_clusters(events, links, invoices)
    if cl.empty:
        return ControlResult("cash vs bank", True, "no bank-linked clusters to compare")

    comp, skip = cl[cl["COMPARABLE"]], cl[~cl["COMPARABLE"]]
    months = comp.groupby(["MONTH", "KWAER"], as_index=False).agg(
        BOOKED=("BOOKED", "sum"),
        BANK=("BANK", "sum"),
        CLUSTERS=("CLUSTER", "size"),
    )
    months["GAP"] = months["BOOKED"] - months["BANK"]
    months["GAP_SHARE"] = months["GAP"] / months["BANK"].where(months["BANK"] != 0)
    months["FAILED"] = (months["GAP_SHARE"].abs() > tolerance) & (months["GAP"].abs() > min_gap)
    failed = months[months["FAILED"]]
    drivers = []
    for r in failed.itertuples():
        c = comp[(comp["MONTH"] == r.MONTH) & (comp["KWAER"] == r.KWAER)]
        # Groups in the direction of the difference of the month explain it.
        c = c.reindex(c["GAP"].mul(np.sign(r.GAP)).sort_values(ascending=False).index).head(5)
        drivers.append(c[["MONTH", "KWAER", "BOOKED", "BANK", "GAP", "N_EVENTS", "N_LINES", "TOP_INVOICES"]])
    skipped = skip.groupby("CURRENCY_PAIRS", as_index=False).agg(CLUSTERS=("CLUSTER", "size"), BOOKED_DC=("BOOKED", "sum"), BANK=("BANK", "sum"))
    over = failed[failed["GAP"] > 0]
    under = failed[failed["GAP"] <= 0]
    summary = (
        f"{len(months)} month x currency cells compared, {len(failed)} outside {tolerance:.0%} and {min_gap:,.0f} "
        f"({len(over)} over-booked: failing). Total booked {comp['BOOKED'].sum():,.0f}, bank {comp['BANK'].sum():,.0f}. "
        f"Cross-currency skipped: {len(skip)} clusters."
    )
    warnings = (
        [f"{len(under)} cells book less cash than bank lines ({under['GAP'].sum():,.0f})"] if len(under) else []
    )
    details = {
        "months": months, "failed": failed, "skipped": skipped,
        "drivers": pd.concat(drivers, ignore_index=True) if drivers else pd.DataFrame(),
    }
    return ControlResult("cash vs bank", over.empty, summary, details, warnings)


def cash_deficit_control(
    events: pd.DataFrame, links: pd.DataFrame, invoices: pd.DataFrame, max_share: float = CASH_DEFICIT_WARNING_SHARE, min_gap: float = 0.0
) -> ControlResult:
    """Control 6 (informative): months with less booked cash than the bank lines it is linked to.

    After the split of ``bank_split.py`` booked cash can never be above the bank, so control 1 cannot fail. Bank
    money that reaches no invoice is the only difference left.

    Args:
        events: payment events after the split.
        links: bank links.
        invoices: invoice items.
        max_share: warn when a month and currency is further below the bank than this.
        min_gap: smaller absolute differences are not reported.

    Returns:
        Result that always passes, with one warning per month and currency.
    """
    cl = reconciliation_clusters(events, links, invoices)
    if cl.empty:
        return ControlResult("cash below bank (informative)", True, "no bank-linked clusters to compare")
    months = cl[cl["COMPARABLE"]].groupby(["MONTH", "KWAER"], as_index=False).agg(BOOKED=("BOOKED", "sum"), BANK=("BANK", "sum"))
    months["DEFICIT"] = months["BANK"] - months["BOOKED"]
    months["DEFICIT_SHARE"] = months["DEFICIT"] / months["BANK"].where(months["BANK"] > 0)
    low = months[(months["DEFICIT_SHARE"] > max_share) & (months["DEFICIT"] > min_gap)].sort_values("DEFICIT", ascending=False)
    warnings = [
        f"{r.MONTH} {r.KWAER}: booked {r.BOOKED:,.0f}, bank {r.BANK:,.0f} ({r.DEFICIT_SHARE:.1%} below the bank)" for r in low.itertuples()
    ]
    summary = (
        f"{len(low)} of {len(months)} month x currency cells are more than {max_share:.0%} below the bank; "
        f"bank money without an invoice {months['DEFICIT'].clip(lower=0).sum():,.0f}."
    )
    return ControlResult("cash below bank (informative)", True, summary, {"months": months, "low": low}, warnings)


def payment_adjustments_control(events_before_split: pd.DataFrame, split_summary: dict) -> ControlResult:
    """Control 7 (informative): payments cut to zero and money moved by the split of bank lines.

    Args:
        events_before_split: payment events with the clipped amounts in ``attrs``.
        split_summary: totals of ``bank_split.split_untraced_cash``.

    Returns:
        Result that always passes.
    """
    a = events_before_split.attrs
    summary = (
        f"Full payments cut to zero because earlier payments exceed the invoice: {a.get('FULL_CLIPPED_N', 0):,} "
        f"({a.get('FULL_CLIPPED_LC', 0.0):,.0f} LC). Cash above the bank lines: {split_summary.get('CLUSTERS_SCALED', 0):,} groups scaled, "
        f"{split_summary.get('EVENTS_SCALED', 0):,} payments, {split_summary.get('MOVED_LC', 0.0):,.0f} LC moved "
        f"({split_summary.get('REST_CASH_LC', 0.0):,.0f} kept as cash, {split_summary.get('REST_NONCASH_LC', 0.0):,.0f} settled without money)."
    )
    return ControlResult("payment adjustments (informative)", True, summary)


def residual_groups(
    items: pd.DataFrame,
    residual_keys: tuple[str, ...] = (RESIDUAL_BSCHL,),
    config: EtlConfig | None = None,
) -> pd.DataFrame:
    """Unchained residual debit items classified into ``MISSED``, ``NO_PARENT_IN_DATA``, ``SELF_CLEARED``, ``REPOSTING``."""
    if items.empty:
        return pd.DataFrame(columns=["GROUP", "ITEM_KEY", "DMBTR"])
    res = items[(items["SHKZG"] == "S") & items["BSCHL"].isin(list(residual_keys))]
    un = res[res["ROOT_INVOICE_KEY"] == res["ITEM_KEY"]].copy()
    if un.empty:
        un["GROUP"] = pd.Series(dtype="object")
        return un
    debit = items[(items["SHKZG"] == "S") & items["AUGBL"].notna()]
    cleared_by = debit.groupby(["BUKRS", "KUNNR", "AUGBL", "AUGGJ"])["ITEM_KEY"].apply(set)
    has_ref = un["REBZG"].notna() & (un["REBZG"].astype(str).str.strip() != "")
    has_cand = [
        bool(cleared_by.get((b, k, n, g), set()) - {i})
        for b, k, n, g, i in zip(un["BUKRS"], un["KUNNR"], un["BELNR"], un["GJAHR"], un["ITEM_KEY"])
    ]
    reposting = (~created_by_payment_clearing(un, items, config)).to_numpy() & ~has_ref.to_numpy()
    un["GROUP"] = np.where(
        un["AUGBL"] == un["BELNR"],
        "SELF_CLEARED",
        np.where(
            reposting & np.array(has_cand, bool),
            "REPOSTING",
            np.where(has_ref | np.array(has_cand, bool), "MISSED", "NO_PARENT_IN_DATA"),
        ),
    )
    return un


def link_field_control(
    items: pd.DataFrame,
    events: pd.DataFrame,
    max_share: float,
    residual_keys: tuple[str, ...] = (RESIDUAL_BSCHL,),
    config: EtlConfig | None = None,
) -> ControlResult:
    """Control 2: unchained residuals (``MISSED`` share of linked cash) and link-field fill rates.

    Args:
        items: customer items with ROOT_INVOICE_KEY.
        events: payment events (total linked cash).
        max_share: largest share of MISSED items in the linked cash.
        residual_keys: posting keys of residual items.
        config: ETL configuration.

    Returns:
        Result with the tables ``groups`` (residual items without a parent, by reason), ``unchained`` (the items),
        ``fill_rates`` (filled part of the link fields) and ``parent_methods`` (how the parent was found).
    """
    if items.empty:
        return ControlResult("link fields", True, "no items")
    res = items[(items["SHKZG"] == "S") & items["BSCHL"].isin(list(residual_keys))]
    un = residual_groups(items, residual_keys, config)
    cash = (
        float(events.loc[events["EVENT_TYPE"].isin(["FULL", "PARTIAL"]), "PAID_AMOUNT_LC"].sum())
        if not events.empty
        else 0.0
    )
    groups = (
        un.groupby("GROUP")
        .agg(ITEMS=("ITEM_KEY", "size"), AMOUNT_LC=("DMBTR", "sum"))
        .reindex(["MISSED", "NO_PARENT_IN_DATA", "SELF_CLEARED", "REPOSTING"])
        .fillna(0)
    )
    groups["ITEMS"] = groups["ITEMS"].astype(int)
    groups["SHARE_OF_LINKED_CASH"] = groups["AMOUNT_LC"] / cash if cash else 0.0
    share = float(groups.loc["MISSED", "SHARE_OF_LINKED_CASH"])
    rates, warnings = _fill_rates(items, res, residual_keys)
    chained = items[items["ROOT_INVOICE_KEY"] != items["ITEM_KEY"]]
    methods = (
        chained.groupby("PARENT_METHOD").agg(ITEMS=("ITEM_KEY", "size"), AMOUNT_LC=("DMBTR", "sum")).reset_index()
        if "PARENT_METHOD" in chained
        else pd.DataFrame()
    )
    without_parent = "; ".join(f"{g} {int(r.ITEMS)} items {r.AMOUNT_LC:,.0f} LC ({r.SHARE_OF_LINKED_CASH:.2%})" for g, r in groups.iterrows())
    summary = f"{len(res) - len(un)} of {len(res)} residual items chained. Without a parent: {without_parent}. MISSED limit {max_share:.2%}."
    if not methods.empty:
        found = ", ".join(f"{r.PARENT_METHOD} {int(r.ITEMS)} items {r.AMOUNT_LC:,.0f} LC" for r in methods.itertuples())
        summary += f" Parent found by: {found}."
    cols = [
        c for c in ("GROUP", "ITEM_KEY", "KUNNR", "BELNR", "GJAHR", "BUDAT", "DMBTR", "WAERS", "ITEM_STATUS", "AUGBL", "REBZG", "ZUONR", "XBLNR")
        if c in un
    ]
    details = {
        "groups": groups.reset_index(), "fill_rates": rates, "parent_methods": methods,
        "unchained": un[cols].sort_values(["GROUP", "DMBTR"], ascending=[True, False]) if len(un) else un[cols],
    }
    return ControlResult("link fields", bool(share <= max_share), summary, details, warnings)


def _filled(frame: pd.DataFrame, col: str) -> float:
    """Share of the rows with a value in a column; NaN when it cannot be told."""
    if col not in frame or frame.empty:
        return float("nan")
    v = frame[col]
    return float((v.notna() & (v.astype(str).str.strip() != "")).mean())


def _fill_rates(items: pd.DataFrame, residuals: pd.DataFrame, residual_keys: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    """Filled part of the fields that chain residual items and cleared items, and the warnings about them."""
    cleared = items[items["ITEM_STATUS"] == "CLEARED"]
    label = f"residual (posting key {', '.join(residual_keys)})"
    rates = pd.DataFrame(
        [{"ITEMS": label, "FIELD": c, "N": len(residuals), "FILLED": _filled(residuals, c)} for c in CHAIN_FIELDS]
        + [{"ITEMS": "cleared", "FIELD": c, "N": len(cleared), "FILLED": _filled(cleared, c)} for c in CLEARING_FIELDS]
    )
    warnings = [f"{r.FIELD} is empty on {1 - r.FILLED:.0%} of the {r.ITEMS} items" for r in rates.itertuples() if r.FILLED < CONTROL_FIELD_MIN_FILL]
    present = [c for c in CHAIN_FIELDS if c in residuals]
    if len(residuals) and present:
        has_any = residuals[present].apply(lambda s: s.notna() & (s.astype(str).str.strip() != "")).any(axis=1)
        if (~has_any).mean() > CONTROL_FIELD_MIN_FILL:
            warnings.append(f"{(~has_any).mean():.0%} of the residual items have no REBZG, ZUONR or XBLNR")
    return rates, warnings


def nonbank_cash_control(events: pd.DataFrame, invoices: pd.DataFrame, max_share: float) -> ControlResult:
    """Control 3: non-bank dated cash share (``AUTO_CLEARING`` + ``CLEARING_REST``)."""
    if events.empty or invoices.empty:
        return ControlResult("cash without bank line", True, "no payment events")
    waers = invoices.drop_duplicates("ITEM_KEY").set_index("ITEM_KEY")["WAERS"]
    ev = events[events["EVENT_TYPE"].isin(["FULL", "PARTIAL", "NONCASH"])].copy()
    if ev.empty:
        return ControlResult("cash without bank line", True, "no dated cash events")
    ev["WAERS"] = ev["ROOT_INVOICE_KEY"].map(waers)
    ev["MONTH"] = pd.to_datetime(ev["EVENT_DATE"]).dt.to_period("M").astype(str)
    ev["KIND"] = np.select(
        [
            ev["LABEL_SOURCE"].isin(BANK_SOURCES) & (ev["EVENT_TYPE"] != "NONCASH"),
            ev["LABEL_SOURCE"] == "AUTO_CLEARING",
            ev["LABEL_SOURCE"] == "CLEARING_REST",
            ev["EVENT_TYPE"] == "NONCASH",
        ],
        ["BANK_LC", "AUTO_LC", "REST_CASH_LC", "NONCASH_LC"],
        "OTHER_LC",
    )
    months = ev.pivot_table(
        index=["MONTH", "WAERS"], columns="KIND", values="PAID_AMOUNT_LC", aggfunc="sum", fill_value=0.0
    ).reset_index()
    for c in ("BANK_LC", "AUTO_LC", "REST_CASH_LC", "NONCASH_LC"):
        if c not in months:
            months[c] = 0.0
    cash = months["BANK_LC"] + months["AUTO_LC"] + months["REST_CASH_LC"]
    months["NONBANK_SHARE"] = (months["AUTO_LC"] + months["REST_CASH_LC"]) / cash.where(cash > 0)
    over = months[months["NONBANK_SHARE"] > max_share].sort_values("AUTO_LC", ascending=False)
    tot_cash = float(cash.sum())
    nonbank = float(months["AUTO_LC"].sum() + months["REST_CASH_LC"].sum())
    share = nonbank / tot_cash if tot_cash else 0.0
    summary = (
        f"Dated cash {tot_cash:,.0f} LC: bank {months['BANK_LC'].sum():,.0f}, "
        f"non-bank {nonbank:,.0f} ({share:.1%}, limit {max_share:.0%}); "
        f"NONCASH {months['NONCASH_LC'].sum():,.0f}. {len(over)} of {len(months)} month x currency cells above the limit."
    )
    return ControlResult("cash without bank line", bool(share <= max_share), summary, {"months": months, "over": over})


def credit_allocation_control(credits: pd.DataFrame) -> ControlResult:
    """Control 4 (informative): summary of clearing-group credit allocation."""
    a = credits.attrs
    if not a:
        return ControlResult("credit allocation (informative)", True, "no allocation totals")
    tot = a.get("GROUP_CREDIT_LC", 0.0) or 0.0
    share = lambda v: f"{v / tot:.1%}" if tot else "n/a"
    summary = (
        f"Clearing-group credits {tot:,.0f} LC: allocated {a['ALLOCATED_LC']:,.0f} ({share(a['ALLOCATED_LC'])}), "
        f"capped {a['CAPPED_LC']:,.0f} ({share(a['CAPPED_LC'])}), "
        f"unallocated {a['UNALLOCATED_LC']:,.0f} ({share(a['UNALLOCATED_LC'])})."
    )
    return ControlResult("credit allocation (informative)", True, summary)


def cross_currency_control(
    events: pd.DataFrame,
    links: pd.DataFrame,
    invoices: pd.DataFrame,
    max_share: float = CROSS_CURRENCY_MAX_SHARE,
) -> ControlResult:
    """Control 5 (informative): bank-dated cash paid into an account in another currency."""
    if events.empty or links.empty or invoices.empty or "KWAER" not in links:
        return ControlResult("cross-currency payments (informative)", True, "no bank-dated cash")
    waers = invoices.drop_duplicates("ITEM_KEY").set_index("ITEM_KEY")["WAERS"]
    ev = events[events["EVENT_TYPE"].isin(["FULL", "PARTIAL"]) & events["LABEL_SOURCE"].isin(BANK_SOURCES)].copy()
    if ev.empty:
        return ControlResult("cross-currency payments (informative)", True, "no bank-dated cash")
    ev["WAERS"] = ev["ROOT_INVOICE_KEY"].map(waers)
    line_ccy = links.groupby("ITEM_KEY")["KWAER"].agg(lambda s: frozenset(s.dropna().astype(str)))
    ev["LINE_CCY"] = ev["ITEM_KEY"].map(line_ccy)
    ev["CROSS"] = [
        isinstance(lc, frozenset) and len(lc) > 0 and w not in lc
        for w, lc in zip(ev["WAERS"], ev["LINE_CCY"])
    ]
    by = (
        ev.groupby("WAERS")
        .apply(
            lambda g: pd.Series(
                {
                    "BANK_LC": float(g["PAID_AMOUNT_LC"].sum()),
                    "CROSS_LC": float(g.loc[g["CROSS"], "PAID_AMOUNT_LC"].sum()),
                    "CROSS_EVENTS": int(g["CROSS"].sum()),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    by["CROSS_SHARE"] = by["CROSS_LC"] / by["BANK_LC"].where(by["BANK_LC"] > 0)
    warn = [
        f"{r.WAERS}: {r.CROSS_LC:,.0f} LC ({r.CROSS_SHARE:.1%}) paid into another currency's bank account"
        for r in by.itertuples()
        if pd.notna(r.CROSS_SHARE) and r.CROSS_SHARE > max_share
    ]
    summary = (
        f"Cross-currency bank-dated cash: {by['CROSS_LC'].sum():,.0f} LC in {int(by['CROSS_EVENTS'].sum()):,} events."
    )
    return ControlResult("cross-currency payments (informative)", True, summary, {"by_currency": by}, warn)


def run_controls(
    invoices: pd.DataFrame,
    items: pd.DataFrame,
    links: pd.DataFrame,
    events: pd.DataFrame,
    config: EtlConfig,
    events_before_split: pd.DataFrame | None = None,
    credits: pd.DataFrame | None = None,
    split_summary: dict | None = None,
) -> list[ControlResult]:
    """Run the FI/bank data controls against ``config`` thresholds.

    Args:
        invoices, items, links, events: tables of the FI step (events after the split).
        config: thresholds.
        events_before_split: events before the split; they add the informative controls about it.
        credits: credit allocations.
        split_summary: totals of the split.

    Returns:
        One result per control. Only "cash vs bank", "link fields" and "cash without bank line" can fail.
    """
    out: list[ControlResult] = []
    if events_before_split is not None:
        pre = cash_reconciliation(
            events_before_split, links, invoices, config.control_cash_tolerance, config.control_cash_min_gap
        )
        out.append(ControlResult("cash vs bank, before split (informative)", True, pre.summary, pre.details))
    out.append(
        cash_reconciliation(events, links, invoices, config.control_cash_tolerance, config.control_cash_min_gap)
    )
    out.append(
        link_field_control(
            items, events, config.control_unchained_residual_max_share, config.residual_posting_keys, config
        )
    )
    out.append(nonbank_cash_control(events, invoices, config.control_nonbank_cash_max_share))
    out.append(cross_currency_control(events, links, invoices))
    out.append(cash_deficit_control(events, links, invoices, min_gap=config.control_cash_min_gap))
    if events_before_split is not None:
        out.append(payment_adjustments_control(events_before_split, split_summary or {}))
    if credits is not None:
        out.append(credit_allocation_control(credits))
    return out
