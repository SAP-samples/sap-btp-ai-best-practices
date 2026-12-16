"""A credit with an invoice reference reduces the line that SAP names.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_credit_lines.py -q
"""

from __future__ import annotations

import pandas as pd

from bdc_etl_reference.fi_bank.invoices import build_credit_allocations, referenced_invoice

D = pd.Timestamp


def _roots() -> pd.DataFrame:
    """One invoice with three lines, stored with the small lines first, and one invoice with one line."""
    rows = [("I1", "228", 359.64, "EUR"), ("I1", "230", 178.08, "EUR"), ("I1", "001", 6421.90, "EUR"), ("I2", "001", 500.0, "GBP")]
    return pd.DataFrame(
        [dict(BUKRS="DEMO", BELNR=b, GJAHR="2026", BUZEI=z, WAERS=w, WRBTR=a, DMBTR=a, ITEM_ROLE="ROOT",
              ITEM_KEY=f"{b}-{z}", ROOT_INVOICE_KEY=f"{b}-{z}") for b, z, a, w in rows]
    )


def _credit(doc: str, line: str | None, ccy: str = "EUR", amount: float = 100.0) -> dict:
    """One credit item with an invoice reference."""
    return dict(ITEM_KEY=f"C-{doc}-{line}-{ccy}", BUKRS="DEMO", BELNR="C", GJAHR="2026", BUZEI="001", BLART="RV", SHKZG="H", REBZG=doc, REBZJ="2026",
                REBZZ=line, WAERS=ccy, WRBTR=amount, DMBTR=amount, CPUDT=D("2026-02-01"), AUGBL=None, AUGGJ=None, AUGDT=pd.NaT)


def test_the_line_that_sap_names_is_used():
    """Named line, named line without leading zeros, no line, unknown line, other currency and unknown document."""
    credits = pd.DataFrame(
        [_credit("I1", "001"), _credit("I1", "1"), _credit("I1", "230"), _credit("I1", None), _credit("I1", "999"), _credit("I2", "001"), _credit("I9", "001")]
    )
    got = referenced_invoice(credits, _roots())
    assert got.iloc[:5].tolist() == ["I1-001", "I1-001", "I1-230", "I1-001", "I1-001"]
    assert got.iloc[5:].isna().all()  # I2 is in GBP, I9 is not an invoice


def test_each_credit_is_counted_once():
    """The credits of the invoice's own lines all reduce line 001, and their total is kept."""
    credits = pd.DataFrame([{**_credit("I1", "001", amount=a), "ITEM_KEY": f"C{i}"} for i, a in enumerate((359.64, 178.08, 5884.18))])
    items = credits.assign(KUNNR="K", ITEM_STATUS="CLEARED")
    headers = pd.DataFrame(columns=["BUKRS", "BELNR", "GJAHR", "CPUDT"])
    out = build_credit_allocations(items, _roots(), headers)
    assert set(out["ROOT_INVOICE_KEY"]) == {"I1-001"} and len(out) == 3
    assert round(out["CREDIT_AMOUNT_DC"].sum(), 2) == 6421.90
