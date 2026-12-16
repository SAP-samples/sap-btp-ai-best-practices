"""Classify which FI items and clearing documents brought actual customer cash."""

from __future__ import annotations

import pandas as pd

DOC = ["BUKRS", "BELNR", "GJAHR"]
CLEARING = ["BUKRS", "AUGBL", "AUGGJ"]


def bank_posting_docs(bank_lines: pd.DataFrame) -> pd.MultiIndex:
    """Documents created by a bank statement line (``FEBEP.NBBLN``)."""
    if not {"BUKRS", "NBBLN", "GJAHR"} <= set(bank_lines.columns) or bank_lines.empty:
        return pd.MultiIndex.from_tuples([], names=DOC)
    b = bank_lines[bank_lines["NBBLN"].notna()]
    b = b[b["NBBLN"].astype(str).str.strip().str.strip("-") != ""]
    if b.empty:
        return pd.MultiIndex.from_tuples([], names=DOC)
    return pd.MultiIndex.from_frame(
        b[["BUKRS", "NBBLN", "GJAHR"]].drop_duplicates().set_axis(DOC, axis=1)
    )


def mark_payment_items(
    items: pd.DataFrame,
    bank_docs: pd.MultiIndex,
    doc_types: tuple[str, ...],
    posting_keys: tuple[str, ...],
) -> pd.DataFrame:
    """Add ``IS_BANK_POSTING``, ``IS_PAYMENT_DOC``, and ``IS_PAYMENT`` to FI items."""
    out = items.copy()
    if out.empty:
        out["IS_BANK_POSTING"] = pd.Series(dtype=bool)
        out["IS_PAYMENT_DOC"] = pd.Series(dtype=bool)
        out["IS_PAYMENT"] = pd.Series(dtype=bool)
        return out
    out["IS_BANK_POSTING"] = pd.MultiIndex.from_frame(out[DOC]).isin(bank_docs)
    credit = out["SHKZG"] == "H"
    blart = out["BLART"] if "BLART" in out else pd.Series("", index=out.index)
    bschl = out["BSCHL"] if "BSCHL" in out else pd.Series("", index=out.index)
    out["IS_PAYMENT_DOC"] = credit & (out["IS_BANK_POSTING"] | blart.isin(list(doc_types)))
    out["IS_PAYMENT"] = out["IS_PAYMENT_DOC"] | (credit & bschl.isin(list(posting_keys)))
    return out


def cash_clearing_docs(items: pd.DataFrame) -> pd.MultiIndex:
    """Clearing documents that brought cash (bank posting, cleared payment item, or payment doc)."""
    cleared = items["AUGBL"].notna()
    other = items["BELNR"] != items["AUGBL"]
    pay = items[items["IS_PAYMENT"] & cleared & other]
    own = items[items["IS_PAYMENT_DOC"] & cleared & ~other] if "IS_PAYMENT_DOC" in items else items.iloc[0:0]
    bank = items.loc[items["IS_BANK_POSTING"], DOC].drop_duplicates().set_axis(CLEARING, axis=1)
    both = pd.concat([pay[CLEARING], own[CLEARING], bank], ignore_index=True).drop_duplicates()
    if both.empty:
        return pd.MultiIndex.from_tuples([], names=CLEARING)
    return pd.MultiIndex.from_frame(both)


def nonbank_payments_by_clearing(items: pd.DataFrame) -> pd.DataFrame:
    """Payment items without a bank statement line, summed per clearing document."""
    p = items[
        items["IS_PAYMENT"]
        & ~items["IS_BANK_POSTING"]
        & items["AUGBL"].notna()
        & (items["BELNR"] != items["AUGBL"])
    ]
    if p.empty:
        return pd.DataFrame(columns=["PAYMENT_LC", "PAYMENT_BUDAT"]).set_index(
            pd.MultiIndex.from_tuples([], names=CLEARING)
        )
    return p.groupby(CLEARING).agg(PAYMENT_LC=("DMBTR", "sum"), PAYMENT_BUDAT=("BUDAT", "min"))
