"""Build canonical AR invoices (roots + residuals) and credit allocations."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..config import EtlConfig
from .credit_chain import origin_weights
from .net_due import net_due_from_item
from .payments import bank_posting_docs, cash_clearing_docs, mark_payment_items

KEY = ["BUKRS", "GJAHR", "BELNR", "BUZEI"]
RESIDUAL_BSCHL = "06"

PARENT_ROOT = "ROOT"
PARENT_REBZG = "REBZG"
PARENT_REFERENCE = "REFERENCE"
PARENT_ONLY = "ONLY_CANDIDATE"
PARENT_LARGEST = "LARGEST_CANDIDATE"


@dataclass
class RawFrames:
    """Typed raw SAP FI/Bank frames loaded from CSV extracts."""

    items: pd.DataFrame
    headers: pd.DataFrame
    bank_lines: pd.DataFrame
    customers: pd.DataFrame
    terms: pd.DataFrame
    customer_company: pd.DataFrame


def item_key(frame: pd.DataFrame) -> pd.Series:
    """Build text key ``BUKRS-GJAHR-BELNR-BUZEI`` for FI items."""
    return (
        frame["BUKRS"].astype(str).str.strip()
        + "-"
        + frame["GJAHR"].astype(str).str.strip()
        + "-"
        + frame["BELNR"].astype(str).str.strip()
        + "-"
        + frame["BUZEI"].astype(str).str.strip()
    )


def third_party_items(raw: RawFrames) -> pd.DataFrame:
    """Third-party customer items (``VBUND`` empty) joined with ``BKPF`` reversal info and ``KNA1.LAND1``."""
    items = raw.items[raw.items["VBUND"].isna()].copy()
    if items.empty:
        return items
    items["ITEM_KEY"] = item_key(items)
    hdr = raw.headers[["BUKRS", "BELNR", "GJAHR", "CPUDT", "STBLG", "STJAH"]].drop_duplicates(
        ["BUKRS", "BELNR", "GJAHR"]
    )
    items = items.merge(hdr, on=["BUKRS", "BELNR", "GJAHR"], how="left")
    rev = (
        raw.headers[["BUKRS", "BELNR", "GJAHR", "BUDAT", "CPUDT"]]
        .drop_duplicates(["BUKRS", "BELNR", "GJAHR"])
        .rename(
            columns={
                "BELNR": "STBLG",
                "GJAHR": "STJAH",
                "BUDAT": "REVERSAL_BUDAT",
                "CPUDT": "REVERSAL_CPUDT",
            }
        )
    )
    items = items.merge(rev, on=["BUKRS", "STBLG", "STJAH"], how="left")
    if not raw.customers.empty:
        cust = raw.customers[["KUNNR", "LAND1"]].drop_duplicates("KUNNR")
        items = items.merge(cust, on="KUNNR", how="left")
    else:
        items["LAND1"] = None
    return items


def created_by_payment_clearing(
    candidates: pd.DataFrame,
    items: pd.DataFrame,
    config: EtlConfig | None = None,
) -> pd.Series:
    """True for items whose creating document is a clearing that brought cash."""
    if candidates.empty:
        return pd.Series(dtype=bool, index=candidates.index)
    if "IS_PAYMENT" not in items:
        doc_types = config.payment_document_types if config else ("DZ",)
        post_keys = config.payment_posting_keys if config else ("15",)
        items = mark_payment_items(
            items,
            pd.MultiIndex.from_tuples([], names=["BUKRS", "BELNR", "GJAHR"]),
            doc_types,
            post_keys,
        )
    with_cash = cash_clearing_docs(items)
    return pd.Series(
        pd.MultiIndex.from_frame(candidates[["BUKRS", "BELNR", "GJAHR"]]).isin(with_cash),
        index=candidates.index,
    )


def _residual_parents(
    items: pd.DataFrame,
    residual_keys: tuple[str, ...] = (RESIDUAL_BSCHL,),
    config: EtlConfig | None = None,
) -> pd.DataFrame:
    """Resolve parent ``ITEM_KEY`` and ``PARENT_METHOD`` for residual items."""
    out = pd.DataFrame(
        {
            "PARENT": pd.Series(index=items.index, dtype="object"),
            "PARENT_METHOD": pd.Series(index=items.index, dtype="object"),
        }
    )
    if items.empty:
        return out

    is_inv = (items["BLART"] == "RV") & (items["SHKZG"] == "S")
    by_ref = (items["SHKZG"] == "S") & items["REBZG"].notna()
    by_doc = (
        items[is_inv | by_ref]
        .drop_duplicates(["BUKRS", "BELNR", "GJAHR"])
        .set_index(["BUKRS", "BELNR", "GJAHR"])["ITEM_KEY"]
    )
    ref = items.loc[by_ref, ["BUKRS", "REBZG", "REBZJ"]]
    out.loc[by_ref, "PARENT"] = [by_doc.get((b, g, j)) for b, g, j in ref.itertuples(index=False)]
    out.loc[by_ref & out["PARENT"].notna(), "PARENT_METHOD"] = PARENT_REBZG

    cols = {
        c: (items[c] if c in items else pd.Series(None, index=items.index, dtype="object"))
        for c in ("ZUONR", "XBLNR")
    }
    frame = items.assign(**cols)
    res = frame[
        (frame["SHKZG"] == "S")
        & frame["BSCHL"].isin(list(residual_keys))
        & frame["REBZG"].isna()
        & (frame["AUGBL"].isna() | (frame["AUGBL"] != frame["BELNR"]))
    ]
    res = res[created_by_payment_clearing(res, frame, config)]
    cleared = frame[(frame["SHKZG"] == "S") & frame["AUGBL"].notna()]
    if res.empty or cleared.empty:
        return out

    own_cols = ["ITEM_KEY", "BUKRS", "KUNNR", "BELNR", "GJAHR", "ZUONR", "XBLNR", "DMBTR"]
    cand = res[own_cols].assign(ROW=res.index).merge(
        cleared[["ITEM_KEY", "BUKRS", "KUNNR", "AUGBL", "AUGGJ", "BELNR", "ZUONR", "XBLNR", "DMBTR"]].add_prefix("P_"),
        left_on=["BUKRS", "KUNNR", "BELNR", "GJAHR"],
        right_on=["P_BUKRS", "P_KUNNR", "P_AUGBL", "P_AUGGJ"],
    )
    cand = cand[cand["ITEM_KEY"] != cand["P_ITEM_KEY"]]
    if cand.empty:
        return out

    own = [{v for v in (z, x) if isinstance(v, str) and v.strip()} for z, x in zip(cand["ZUONR"], cand["XBLNR"])]
    other = [
        {v for v in (x, z, b) if isinstance(v, str) and v.strip()}
        for x, z, b in zip(cand["P_XBLNR"], cand["P_ZUONR"], cand["P_BELNR"])
    ]
    cand["MATCH"] = [bool(a & b) for a, b in zip(own, other)]
    cand["COVERS"] = cand["P_DMBTR"] >= cand["DMBTR"]
    cand["N_CANDIDATES"] = cand.groupby("ROW")["P_ITEM_KEY"].transform("size")
    best = cand.sort_values(["ROW", "MATCH", "COVERS", "P_DMBTR"], ascending=[True, False, False, False])
    best = best.drop_duplicates("ROW").set_index("ROW")

    method = pd.Series(PARENT_LARGEST, index=best.index, dtype="object")
    method[best["N_CANDIDATES"] == 1] = PARENT_ONLY
    method[best["MATCH"]] = PARENT_REFERENCE
    out.loc[best.index, "PARENT"] = best["P_ITEM_KEY"]
    out.loc[best.index, "PARENT_METHOD"] = method
    return out


def _root_keys(
    items: pd.DataFrame,
    residual_keys: tuple[str, ...] = (RESIDUAL_BSCHL,),
    config: EtlConfig | None = None,
) -> pd.DataFrame:
    """Resolve ``ROOT_INVOICE_KEY`` through multi-level residual chains."""
    links = _residual_parents(items, residual_keys, config)
    key_to_parent = {k: v for k, v in zip(items["ITEM_KEY"], links["PARENT"]) if isinstance(v, str)}
    roots = []
    for key in items["ITEM_KEY"]:
        seen, cur = set(), key
        while key_to_parent.get(cur) and cur not in seen:
            seen.add(cur)
            cur = key_to_parent[cur]
        roots.append(cur)
    return pd.DataFrame(
        {"ROOT_INVOICE_KEY": roots, "PARENT_METHOD": links["PARENT_METHOD"].to_numpy()},
        index=items.index,
    )


def build_invoices(raw: RawFrames, config: EtlConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build invoices + residuals and annotated third-party items."""
    cols = [
        "ITEM_KEY", "ROOT_INVOICE_KEY", "ITEM_ROLE", "BUKRS", "BELNR", "GJAHR", "BUZEI", "KUNNR",
        "LAND1", "WAERS", "WRBTR", "DMBTR", "BLDAT", "BUDAT", "CPUDT", "ZFBDT", "ZTERM",
        "NET_DUE_DATE", "ITEM_STATUS", "AUGBL", "AUGGJ", "AUGDT", "IS_REVERSED", "STBLG",
        "REVERSAL_BUDAT", "REVERSAL_CPUDT", "IN_WINDOW", "PARENT_METHOD",
    ]
    items = third_party_items(raw)
    if items.empty:
        return pd.DataFrame(columns=cols), items

    items = mark_payment_items(
        items,
        bank_posting_docs(raw.bank_lines),
        config.payment_document_types,
        config.payment_posting_keys,
    )
    chains = _root_keys(items, config.residual_posting_keys, config)
    items["ROOT_INVOICE_KEY"] = chains["ROOT_INVOICE_KEY"]
    items["PARENT_METHOD"] = chains["PARENT_METHOD"]
    is_inv = (items["BLART"] == "RV") & (items["SHKZG"] == "S")
    is_res = (items["SHKZG"] == "S") & ~is_inv & (items["ROOT_INVOICE_KEY"] != items["ITEM_KEY"])
    inv = items[is_inv | is_res].copy()
    if inv.empty:
        return pd.DataFrame(columns=cols), items

    inv["ITEM_ROLE"] = "ROOT"
    inv.loc[is_res[is_inv | is_res], "ITEM_ROLE"] = "RESIDUAL"
    inv.loc[inv["ITEM_ROLE"] == "ROOT", "PARENT_METHOD"] = PARENT_ROOT
    inv["NET_DUE_DATE"] = net_due_from_item(inv["ZFBDT"], inv["ZBD1T"], inv["ZBD2T"], inv["ZBD3T"])
    inv["IS_REVERSED"] = inv["STBLG"].notna()
    root_budat = inv.loc[inv["ITEM_ROLE"] == "ROOT"].set_index("ITEM_KEY")["BUDAT"]
    inv["IN_WINDOW"] = inv["ROOT_INVOICE_KEY"].map(root_budat) >= pd.Timestamp(config.period_start)
    return inv[cols].reset_index(drop=True), items


def referenced_invoice(credits: pd.DataFrame, roots: pd.DataFrame) -> pd.Series:
    """Invoice that each credit refers to, in the currency of the credit.

    An invoice document can have several lines, and each line is an invoice of its own. SAP names the line in
    ``REBZZ``. A credit that names no line of the document goes to its first line.

    Args:
        credits: credit items with BUKRS, REBZG, REBZJ, REBZZ, WAERS.
        roots: root invoices.

    Returns:
        ROOT_INVOICE_KEY per credit, aligned with ``credits``; missing when the document is not an invoice.
    """
    doc = ["BUKRS", "REBZG", "REBZJ", "WAERS"]
    lines = roots.rename(columns={"BELNR": "REBZG", "GJAHR": "REBZJ"})[[*doc, "BUZEI", "ROOT_INVOICE_KEY"]]
    lines = lines.assign(LINE=lines["BUZEI"].astype(str).str.strip().str.zfill(3)).sort_values("LINE", kind="stable")
    wanted = credits[doc].assign(LINE=credits["REBZZ"].fillna("").astype(str).str.strip().str.zfill(3))
    exact = wanted.merge(lines.drop_duplicates([*doc, "LINE"])[[*doc, "LINE", "ROOT_INVOICE_KEY"]], on=[*doc, "LINE"], how="left")
    first = wanted.merge(lines.drop_duplicates(doc)[[*doc, "ROOT_INVOICE_KEY"]], on=doc, how="left")
    key = exact["ROOT_INVOICE_KEY"].where(exact["ROOT_INVOICE_KEY"].notna(), first["ROOT_INVOICE_KEY"])
    return pd.Series(key.to_numpy(), index=credits.index, dtype=object)


def build_credit_allocations(
    items: pd.DataFrame,
    invoices: pd.DataFrame,
    headers: pd.DataFrame,
    max_hops: int = 5,
) -> pd.DataFrame:
    """Allocate customer credits (``RV``/``DG`` credit items) to root invoices with strict ``KNOWN_DATE``."""
    out_cols = [
        "ROOT_INVOICE_KEY", "CREDIT_ITEM_KEY", "METHOD",
        "CREDIT_AMOUNT_DC", "CREDIT_AMOUNT_LC", "CREDIT_ENTRY_DATE", "KNOWN_DATE",
    ]
    if items.empty or invoices.empty:
        empty = pd.DataFrame(columns=out_cols)
        empty.attrs.update(GROUP_CREDIT_DC=0.0, GROUP_CREDIT_LC=0.0, ALLOCATED_LC=0.0, CAPPED_LC=0.0, UNALLOCATED_LC=0.0)
        return empty

    credits = items[(items["SHKZG"] == "H") & items["BLART"].isin(["RV", "DG"])].copy()
    if credits.empty:
        empty = pd.DataFrame(columns=out_cols)
        empty.attrs.update(GROUP_CREDIT_DC=0.0, GROUP_CREDIT_LC=0.0, ALLOCATED_LC=0.0, CAPPED_LC=0.0, UNALLOCATED_LC=0.0)
        return empty

    roots = invoices[invoices["ITEM_ROLE"] == "ROOT"]

    ref = credits[credits["REBZG"].notna()].copy()
    if not ref.empty:
        ref["ROOT_INVOICE_KEY_INV"] = referenced_invoice(ref, roots)
        ref = ref.dropna(subset=["ROOT_INVOICE_KEY_INV"])
        out_ref = pd.DataFrame(
            {
                "ROOT_INVOICE_KEY": ref["ROOT_INVOICE_KEY_INV"],
                "CREDIT_ITEM_KEY": ref["ITEM_KEY"],
                "METHOD": "REFERENCE",
                "CREDIT_AMOUNT_DC": ref["WRBTR"],
                "CREDIT_AMOUNT_LC": ref["DMBTR"],
                "CREDIT_ENTRY_DATE": ref["CPUDT"],
                "KNOWN_DATE": ref["CPUDT"],
            }
        )
    else:
        out_ref = pd.DataFrame(columns=out_cols)

    ref_keys = set(ref["ITEM_KEY"]) if not ref.empty else set()
    grp = credits[~credits["ITEM_KEY"].isin(ref_keys) & credits["AUGBL"].notna()]
    gk = ["BUKRS", "AUGBL", "AUGGJ", "WAERS"]
    if not grp.empty:
        grp = (
            grp.groupby(gk, dropna=False)
            .agg(
                ITEM_KEY=("ITEM_KEY", lambda k: k.iloc[0] if len(k) == 1 else None),
                N_CREDITS=("ITEM_KEY", "size"),
                WRBTR=("WRBTR", "sum"),
                DMBTR=("DMBTR", "sum"),
                CPUDT=("CPUDT", "min"),
                LAST_CPUDT=("CPUDT", "max"),
                AUGDT=("AUGDT", "max"),
            )
            .reset_index()
        )
        grp["ITEM_KEY"] = grp["ITEM_KEY"].where(
            grp["ITEM_KEY"].notna(),
            "GROUP:" + grp["BUKRS"] + "-" + grp["AUGGJ"] + "-" + grp["AUGBL"] + "-" + grp["WAERS"],
        )
        debit = items[
            (items["SHKZG"] == "S")
            & items["AUGBL"].notna()
            & (items["WRBTR"] > 0)
            & (items["BELNR"] != items["AUGBL"])
        ]
        dd = debit[gk + ["ITEM_KEY", "WRBTR"]].merge(grp[gk], on=gk).rename(
            columns={"ITEM_KEY": "DEBIT_KEY", "WRBTR": "DEBIT_WRBTR"}
        )
        if not dd.empty:
            dd["SHARE"] = dd["DEBIT_WRBTR"] / dd.groupby(gk)["DEBIT_WRBTR"].transform("sum")
            cash_docs = cash_clearing_docs(items) if "IS_PAYMENT" in items else None
            weights = origin_weights(dd["DEBIT_KEY"], items, invoices, max_hops, cash_docs).rename(
                columns={"ITEM_KEY": "DEBIT_KEY"}
            )
            m = grp.merge(dd[gk + ["DEBIT_KEY", "SHARE"]], on=gk).merge(weights, on="DEBIT_KEY")
            root_ccy = roots.drop_duplicates("ROOT_INVOICE_KEY").set_index("ROOT_INVOICE_KEY")["WAERS"]
            m = m[m["ROOT_INVOICE_KEY"].map(root_ccy) == m["WAERS"]]
            if not m.empty:
                m["PART"] = m["SHARE"] * m["WEIGHT"]
                m = m.groupby(["ITEM_KEY"] + gk + ["ROOT_INVOICE_KEY"], as_index=False, dropna=False).agg(
                    PART=("PART", "sum"),
                    WRBTR=("WRBTR", "first"),
                    DMBTR=("DMBTR", "first"),
                    CPUDT=("CPUDT", "first"),
                    LAST_CPUDT=("LAST_CPUDT", "first"),
                    AUGDT=("AUGDT", "first"),
                )
                clr = (
                    headers[["BUKRS", "BELNR", "GJAHR", "CPUDT"]]
                    .rename(columns={"BELNR": "AUGBL", "GJAHR": "AUGGJ", "CPUDT": "CLEARING_CPUDT"})
                    .drop_duplicates(["BUKRS", "AUGBL", "AUGGJ"])
                )
                m = m.merge(clr, on=["BUKRS", "AUGBL", "AUGGJ"], how="left")
                clearing_known = m["CLEARING_CPUDT"].fillna(m["AUGDT"])
                out_grp = pd.DataFrame(
                    {
                        "ROOT_INVOICE_KEY": m["ROOT_INVOICE_KEY"],
                        "CREDIT_ITEM_KEY": m["ITEM_KEY"],
                        "METHOD": "CLEARING_GROUP",
                        "CREDIT_AMOUNT_DC": m["WRBTR"] * m["PART"],
                        "CREDIT_AMOUNT_LC": m["DMBTR"] * m["PART"],
                        "CREDIT_ENTRY_DATE": m["CPUDT"],
                        "KNOWN_DATE": pd.concat([m["LAST_CPUDT"], clearing_known], axis=1).max(axis=1),
                    }
                )
            else:
                out_grp = pd.DataFrame(columns=out_cols)
        else:
            out_grp = pd.DataFrame(columns=out_cols)
        grp_dc_tot = float(grp["WRBTR"].sum())
        grp_lc_tot = float(grp["DMBTR"].sum())
    else:
        out_grp = pd.DataFrame(columns=out_cols)
        grp_dc_tot = 0.0
        grp_lc_tot = 0.0

    amount = roots.drop_duplicates("ROOT_INVOICE_KEY").set_index("ROOT_INVOICE_KEY")["WRBTR"]
    parts = []
    if not out_ref.empty:
        parts.append(out_ref.assign(_REF=0))
    if not out_grp.empty:
        parts.append(out_grp.assign(_REF=1))
    if not parts:
        empty = pd.DataFrame(columns=out_cols)
        empty.attrs.update(
            GROUP_CREDIT_DC=grp_dc_tot,
            GROUP_CREDIT_LC=grp_lc_tot,
            ALLOCATED_LC=0.0,
            CAPPED_LC=0.0,
            UNALLOCATED_LC=grp_lc_tot,
        )
        return empty

    allc = pd.concat(parts, ignore_index=True)
    for c in ("CREDIT_AMOUNT_DC", "CREDIT_AMOUNT_LC"):
        allc[c] = allc[c].astype(float)
    allc["KNOWN_DATE"] = pd.to_datetime(allc["KNOWN_DATE"])
    allc = allc.sort_values(["ROOT_INVOICE_KEY", "KNOWN_DATE", "_REF"], kind="stable")
    before = allc.groupby("ROOT_INVOICE_KEY")["CREDIT_AMOUNT_DC"].cumsum() - allc["CREDIT_AMOUNT_DC"]
    cap = allc["ROOT_INVOICE_KEY"].map(amount)
    room = (cap - before.clip(upper=cap)).clip(lower=0)
    is_grp = allc["_REF"] == 1
    allowed = allc["CREDIT_AMOUNT_DC"].where(~is_grp, allc["CREDIT_AMOUNT_DC"].clip(upper=room))
    f = (allowed / allc["CREDIT_AMOUNT_DC"].where(allc["CREDIT_AMOUNT_DC"] != 0)).fillna(1.0).clip(0, 1)
    capped_lc = float((allc.loc[is_grp, "CREDIT_AMOUNT_LC"] * (1 - f[is_grp])).sum())
    allc.loc[is_grp, "CREDIT_AMOUNT_LC"] = allc.loc[is_grp, "CREDIT_AMOUNT_LC"] * f[is_grp]
    allc.loc[is_grp, "CREDIT_AMOUNT_DC"] = allowed[is_grp]
    out_ref = allc[~is_grp].drop(columns="_REF")
    out_grp = allc[is_grp].drop(columns="_REF")
    out_grp = out_grp[out_grp["CREDIT_AMOUNT_DC"].abs() > 0.005]
    out = pd.concat([out_ref, out_grp], ignore_index=True)
    allocated = float(out_grp["CREDIT_AMOUNT_LC"].sum())
    out.attrs.update(
        GROUP_CREDIT_DC=grp_dc_tot,
        GROUP_CREDIT_LC=grp_lc_tot,
        ALLOCATED_LC=allocated,
        CAPPED_LC=capped_lc,
        UNALLOCATED_LC=grp_lc_tot - allocated - capped_lc,
    )
    return out
