"""Payment events as tables give the same rows as the item-by-item loop, one case per rule.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_payment_events.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from bdc_etl_reference.fi_bank import outcomes
from bdc_etl_reference.fi_bank.bank_link import CHAIN_PENDING

D = pd.Timestamp
AUTO = "AUTOUSER"


def _invoice(key: str, **extra) -> dict:
    """One cleared root invoice."""
    row = dict(
        ITEM_KEY=key, ROOT_INVOICE_KEY=key, ITEM_ROLE="ROOT", ITEM_STATUS="CLEARED", BUKRS="DEMO", GJAHR="2026", WRBTR=100.0, DMBTR=110.0,
        CPUDT=D("2026-01-05"), AUGBL=f"C-{key}", AUGGJ="2026", AUGDT=D("2026-02-10"), IS_REVERSED=False, REVERSAL_BUDAT=pd.NaT,
        REVERSAL_CPUDT=pd.NaT, STBLG=None,
    )
    return {**row, **extra}


@pytest.fixture()
def data() -> dict:
    """Invoices that reach every rule, in mixed order."""
    invoices = pd.DataFrame(
        [
            _invoice("censor"),
            _invoice("reversed", IS_REVERSED=True, REVERSAL_BUDAT=D("2026-01-20"), REVERSAL_CPUDT=D("2026-01-21"), STBLG="S-1"),
            _invoice("chain-a", ITEM_STATUS="CLEARED"),
            _invoice("open", ITEM_STATUS="OPEN", AUGBL=None, AUGGJ=None, AUGDT=pd.NaT),
            _invoice("linked"),
            _invoice("chain-a2", ROOT_INVOICE_KEY="chain-a", ITEM_ROLE="RESIDUAL", WRBTR=30.0, DMBTR=33.0, CPUDT=D("2026-02-01")),
            _invoice("linked-credit"),
            _invoice("linked-over-credit"),
            _invoice("linked-before-entry"),
            _invoice("pending"),
            _invoice("chain-end"),
            _invoice("chain-end-no-known"),
            _invoice("auto"),
            _invoice("auto-no-cash"),
            _invoice("auto-chain"),
            _invoice("censor-early-payment"),
            _invoice("censor-no-header"),
            _invoice("residual-only", ITEM_ROLE="RESIDUAL"),
        ]
    )
    keys = [k for k in invoices["ITEM_KEY"] if k not in ("open", "censor-no-header")]
    headers = pd.DataFrame(
        [
            dict(BUKRS="DEMO", BELNR=f"C-{k}", GJAHR="2026", CPUDT=D("2026-02-11"), USNAM=AUTO if k in ("auto", "auto-no-cash") else "PERSON")
            for k in keys
        ]
        + [dict(BUKRS="DEMO", BELNR="E-auto", GJAHR="2026", CPUDT=D("2026-03-11"), USNAM=AUTO)]
    )
    links = pd.DataFrame(
        [
            dict(ITEM_KEY=k, KUKEY=k, ESNUM="1", VALUT=D(v), LINK_KNOWN_DATE=D("2026-02-12"), LINK_PATH=p, KWBTR=100.0, KWAER="EUR",
                 AUGBL=f"C-{k}", AUGGJ="2026", AUGDT=D("2026-02-10"))
            for k, v, p in (
                ("linked", "2026-02-09", "DIRECT"), ("linked-credit", "2026-02-08", "INDIRECT"), ("linked-over-credit", "2026-02-08", "CHAIN"),
                ("linked-before-entry", "2026-01-01", "DIRECT"), ("chain-a", "2026-02-02", "DIRECT"), ("chain-a2", "2026-02-20", "DIRECT"),
            )
        ]
    )
    credits = pd.DataFrame(
        [
            dict(ROOT_INVOICE_KEY="linked-credit", CREDIT_AMOUNT_DC=25.0, CREDIT_AMOUNT_LC=27.5),
            dict(ROOT_INVOICE_KEY="linked-over-credit", CREDIT_AMOUNT_DC=150.0, CREDIT_AMOUNT_LC=165.0),
        ]
    )
    status = pd.DataFrame(
        [
            dict(ITEM_KEY="pending", STATUS=CHAIN_PENDING, END_AUGBL=None, END_AUGGJ=None, END_AUGDT=pd.NaT, END_KNOWN_DATE=pd.NaT),
            dict(ITEM_KEY="chain-end", STATUS="DONE", END_AUGBL="E-1", END_AUGGJ="2026", END_AUGDT=D("2026-03-01"), END_KNOWN_DATE=D("2026-03-02")),
            dict(ITEM_KEY="chain-end-no-known", STATUS="DONE", END_AUGBL="E-2", END_AUGGJ="2026", END_AUGDT=D("2026-03-05"), END_KNOWN_DATE=pd.NaT),
            dict(ITEM_KEY="auto-chain", STATUS="DONE", END_AUGBL="E-auto", END_AUGGJ="2026", END_AUGDT=D("2026-03-10"), END_KNOWN_DATE=D("2026-03-11")),
        ]
    ).set_index("ITEM_KEY")
    payment = dict(BUKRS="DEMO", SHKZG="H", BLART="DZ", AUGGJ="2026", GJAHR="2026", IS_PAYMENT=True, IS_PAYMENT_DOC=True, IS_BANK_POSTING=False)
    items = pd.DataFrame(
        [
            {**payment, "BELNR": "P1", "AUGBL": "C-censor-early-payment", "BUDAT": D("2026-02-03")},
            {**payment, "BELNR": "P2", "AUGBL": "C-auto", "BUDAT": D("2026-02-10")},
            {**payment, "BELNR": "P3", "AUGBL": "E-auto", "BUDAT": D("2026-03-10")},
        ]
    )
    return dict(invoices=invoices, links=links, credits=credits, items=items, headers=headers, chain_status=status)


def _events(data: dict, users=(AUTO,)) -> pd.DataFrame:
    """Events of the fixture."""
    return outcomes.build_payment_events(**data, auto_clearing_users=users)


@pytest.mark.parametrize("users", [(AUTO,), ()])
def test_tables_and_loop_give_the_same_events(data, monkeypatch, users):
    """Same rows, order, dates and amounts when every invoice goes through the loop."""
    tables = _events(data, users)
    monkeypatch.setattr(outcomes, "single_item_mask", lambda invoices: pd.Series(False, index=invoices.index))
    loop = _events(data, users)
    pd.testing.assert_frame_equal(tables, loop, check_dtype=False)
    assert tables.attrs == loop.attrs


def test_each_rule(data):
    """The event of every case is the expected one."""
    ev = _events(data).set_index("ITEM_KEY")
    assert "open" not in ev.index and "pending" not in ev.index and "residual-only" not in ev.index
    got = {k: (ev.loc[k, "EVENT_TYPE"], ev.loc[k, "LABEL_SOURCE"], str(ev.loc[k, "EVENT_DATE"].date())) for k in ev.index}
    assert got == {
        "censor": ("CENSOR", "CLEARING", "2026-02-10"),
        "reversed": ("REVERSED", "REVERSAL", "2026-01-20"),
        "chain-a": ("PARTIAL", "DIRECT", "2026-02-02"),
        "chain-a2": ("FULL", "DIRECT", "2026-02-20"),
        "linked": ("FULL", "DIRECT", "2026-02-09"),
        "linked-credit": ("FULL", "INDIRECT", "2026-02-08"),
        "linked-over-credit": ("FULL", "CHAIN", "2026-02-08"),
        "linked-before-entry": ("FULL", "DIRECT", "2026-01-05"),
        "chain-end": ("CENSOR", "CHAIN_CLEARING", "2026-03-01"),
        "chain-end-no-known": ("CENSOR", "CHAIN_CLEARING", "2026-03-05"),
        "auto": ("FULL", "AUTO_CLEARING", "2026-02-10"),
        "auto-no-cash": ("CENSOR", "CLEARING", "2026-02-10"),
        "auto-chain": ("FULL", "AUTO_CLEARING", "2026-03-10"),
        "censor-early-payment": ("CENSOR", "CLEARING", "2026-02-03"),
        "censor-no-header": ("CENSOR", "CLEARING", "2026-02-10"),
    }
    assert ev.loc["linked-credit", "PAID_AMOUNT_DC"] == 75.0 and ev.loc["linked-over-credit", "PAID_AMOUNT_DC"] == 0.0
    # Without a header the clearing is known one day after the last document that is in the extract.
    assert str(ev.loc["censor-no-header", "KNOWN_DATE"].date()) == "2026-03-12"
    assert str(ev.loc["chain-end-no-known", "KNOWN_DATE"].date()) == "2026-03-12"
