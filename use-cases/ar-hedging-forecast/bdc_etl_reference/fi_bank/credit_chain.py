"""Backward walk from cleared debit items to root invoices for credit allocation."""

from __future__ import annotations

import numpy as np
import pandas as pd

DOC = ["BUKRS", "BELNR", "GJAHR"]
CLEARING = ["BUKRS", "AUGBL", "AUGGJ"]


def origin_weights(
    targets: pd.Series,
    items: pd.DataFrame,
    invoices: pd.DataFrame,
    max_hops: int = 5,
    cash_docs: pd.MultiIndex | None = None,
) -> pd.DataFrame:
    """Trace each target debit item back to root invoices (weights sum to <= 1)."""
    cols = ["ITEM_KEY", "ROOT_INVOICE_KEY", "WEIGHT"]
    if len(targets) == 0 or invoices.empty:
        return pd.DataFrame(columns=cols)

    root_of = invoices.drop_duplicates("ITEM_KEY").set_index("ITEM_KEY")["ROOT_INVOICE_KEY"]
    debit = items[items["SHKZG"] == "S"]
    cleared = debit[debit["AUGBL"].notna() & (debit["AUGBL"] != debit["BELNR"]) & (debit["DMBTR"] > 0)]
    cleared = cleared[CLEARING + ["ITEM_KEY", "KUNNR", "DMBTR"]].rename(
        columns={"ITEM_KEY": "PARENT", "KUNNR": "P_KUNNR"}
    )
    created = debit[debit["AUGBL"].isna() | (debit["AUGBL"] != debit["BELNR"])]
    created = created[["ITEM_KEY", "BUKRS", "BELNR", "GJAHR", "KUNNR", "DMBTR"]].rename(
        columns={
            "ITEM_KEY": "CUR",
            "BELNR": "AUGBL",
            "GJAHR": "AUGGJ",
            "KUNNR": "C_KUNNR",
            "DMBTR": "C_DMBTR",
        }
    )
    opened_all = created.groupby(CLEARING)["C_DMBTR"].sum().rename("OPENED_ALL")
    opened_cust = created.groupby(CLEARING + ["C_KUNNR"])["C_DMBTR"].sum().rename("OPENED_CUST")

    frontier = pd.DataFrame({"ITEM_KEY": pd.Series(targets).drop_duplicates().to_numpy()})
    frontier["CUR"] = frontier["ITEM_KEY"]
    frontier["WEIGHT"] = 1.0
    out = []
    for hop in range(max_hops + 1):
        if frontier.empty:
            break
        is_inv = frontier["CUR"].isin(root_of.index)
        done = frontier[is_inv]
        if len(done):
            out.append(
                pd.DataFrame(
                    {
                        "ITEM_KEY": done["ITEM_KEY"],
                        "ROOT_INVOICE_KEY": done["CUR"].map(root_of),
                        "WEIGHT": done["WEIGHT"],
                    }
                )
            )
        rest = frontier[~is_inv]
        if rest.empty or hop == max_hops:
            break
        step = rest.merge(created, on="CUR")
        if cash_docs is not None and len(cash_docs):
            step = step[~pd.MultiIndex.from_frame(step[CLEARING]).isin(cash_docs)]
        if step.empty:
            break
        par = step.merge(cleared, on=CLEARING)
        par = par[par["PARENT"] != par["CUR"]]
        if par.empty:
            break
        par["SAME"] = par["P_KUNNR"] == par["C_KUNNR"]
        has_same = par.groupby(["ITEM_KEY", "CUR"])["SAME"].transform("any")
        par = par[par["SAME"] | ~has_same]
        cleared_total = par.groupby(["ITEM_KEY", "CUR"])["DMBTR"].transform("sum")
        opened = np.where(
            par["SAME"],
            par.join(opened_cust, on=CLEARING + ["C_KUNNR"])["OPENED_CUST"],
            par.join(opened_all, on=CLEARING)["OPENED_ALL"],
        )
        denom = np.maximum(cleared_total.to_numpy(float), np.nan_to_num(opened.astype(float)))
        par["WEIGHT"] = par["WEIGHT"] * par["DMBTR"] / denom
        frontier = (
            par.groupby(["ITEM_KEY", "PARENT"], as_index=False)["WEIGHT"]
            .sum()
            .rename(columns={"PARENT": "CUR"})
        )
        frontier = frontier[frontier["WEIGHT"] > 1e-9]
    if not out:
        return pd.DataFrame(columns=cols)
    res = pd.concat(out, ignore_index=True)
    return res.groupby(["ITEM_KEY", "ROOT_INVOICE_KEY"], as_index=False)["WEIGHT"].sum()[cols]
