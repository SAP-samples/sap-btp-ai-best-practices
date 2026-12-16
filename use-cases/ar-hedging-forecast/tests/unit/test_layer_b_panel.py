"""Layer B: past rates without the own answer, rate in the order currency, split of invoices over orders.

Every order and invoice below is invented to test one rule.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_layer_b_panel.py -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.forecasting.cohort_rules import assign_cohort_month, pool_small_payers
from app.forecasting.config import ForecastConfig, load_forecast_config
from app.forecasting.layer_b_features import build_layer_b_features, pooled_status_rate
from app.forecasting.layer_b_panel import (
    build_snapshot_panel_and_billing,
    cycle_billing_of_cut,
    future_billing_by_horizon,
    invoice_order_rows,
    panel_of_cut,
    pool_order_lines,
    realized_billing,
)
from bdc_etl_reference.sd_orders import OrderHistory, reconstruct_open_orders

D = pd.Timestamp


def _items(origin="2026-03-24", **over) -> pd.DataFrame:
    """One open order item at one cut-off."""
    row = dict(ORIGIN=D(origin), VBELN="O1", POSNR="10", PAYER="P1", WAERK="USD", VKORG="ORG1", AUART="T1", ZTERM="Z1", STATUS="EDATU_H1",
               OPEN_DC=100.0, OPEN_EUR=200_000.0, ERDAT=D("2026-03-01"), EDATU_T0=D("2026-04-10"), DELIVERED_SHARE=0.5, CONFIRMED_SHARE=0.5)
    return pd.DataFrame([{**row, **over}])


def _invoice(key="I1", budat="2026-04-05", cpudt=None, dc=100.0, eur=90.0, **over) -> dict:
    """One original invoice."""
    return {**dict(ROOT_INVOICE_KEY=key, KUNNR="P1", WAERS="USD", SALES_ORG="ORG1", BUDAT=D(budat), CPUDT=D(cpudt or budat),
                   WRBTR=dc, DMBTR=eur, ITEM_ROLE="ROOT", IN_WINDOW=True), **over}


def _links(*rows) -> pd.DataFrame:
    """Invoice-order links (invoice, order, share)."""
    return pd.DataFrame([dict(ROOT_INVOICE_KEY=i, VBELN=o, POSNR="10", ALLOC_SHARE=s) for i, o, s in rows],
                        columns=["ROOT_INVOICE_KEY", "VBELN", "POSNR", "ALLOC_SHARE"])


LINE_OF_ITEM = pd.DataFrame([dict(VBELN="O1", POSNR="10", LINE="P1", WAERK="USD", STATUS="EDATU_H1")])


def _panel(rates) -> pd.DataFrame:
    """Panel of one line with the given rate per cut-off month, months ahead k = 1."""
    rows = []
    for month, rate in rates.items():
        origin = D(f"{month}-24")
        rows.append(dict(ORIGIN=origin, LINE="P1", WAERK="USD", STATUS="S", OPEN_DC=100.0, OPEN_EUR=100_000.0, HORIZON_K=1,
                         TARGET_MONTH=pd.Period(month, "M") + 1, BILLED_DC=100.0 * rate, BILLED_EUR=100_000.0 * rate,
                         KNOWN_DATE_MAX=(pd.Period(month, "M") + 1).end_time.normalize(), RATE=rate))
    return pd.DataFrame(rows)


RATES = {f"2025-{m:02d}": r for m, r in ((1, 0.1), (2, 0.2), (3, 0.3), (4, 0.4), (5, 0.8), (6, 0.5), (7, 0.6))}


def _context(rates) -> pd.DataFrame:
    """Context of the cut-off of September 2025."""
    panel = _panel(rates)
    query = panel.iloc[:1].drop(columns=["HORIZON_K", "TARGET_MONTH", "BILLED_DC", "BILLED_EUR", "KNOWN_DATE_MAX", "RATE"])
    return build_layer_b_features(panel, query, D("2025-09-24"), 1, ForecastConfig())[0].set_index("ORIGIN")


def test_a_past_line_does_not_see_its_own_answer_nor_a_later_one():
    """Changing the result of May changes neither the past rate of May nor the one of earlier cut-offs."""
    before, after = _context(RATES), _context({**RATES, "2025-05": 0.0})
    may = D("2025-05-24")
    for col in ("LINE_RATE_PREV3", "CCY_STATUS_RATE_PREV6"):
        pd.testing.assert_series_equal(before.loc[:may, col], after.loc[:may, col])
    assert before.loc[may, "RATE"] == 0.8 and after.loc[may, "RATE"] == 0.0
    assert before.loc[may, "LINE_RATE_PREV3"] == pytest.approx((0.1 + 0.2 + 0.3) / 3)  # April is not known yet on 24 May


def test_pooled_rate_needs_enough_open_amount():
    """Below 50,000 EUR open, the rate of the status over all currencies is used."""
    rows = pd.DataFrame([dict(WAERK="USD", STATUS="S", BILLED_DC=90.0, OPEN_DC=100.0, BILLED_EUR=9_000.0, OPEN_EUR=10_000.0),
                         dict(WAERK="EUR", STATUS="S", BILLED_DC=1e5, OPEN_DC=1e6, BILLED_EUR=1e5, OPEN_EUR=1e6)])
    query = pd.DataFrame([dict(WAERK="USD", STATUS="S")])
    assert pooled_status_rate(rows, query, 50_000.0)[0] == pytest.approx(109_000 / 1_010_000)
    assert pooled_status_rate(rows, query, 5_000.0)[0] == pytest.approx(0.9)


def test_rate_is_in_the_order_currency():
    """A USD order invoiced in full has rate 1 even when the dollar fell 10 %."""
    rows = invoice_order_rows(pd.DataFrame([_invoice(dc=100.0, eur=180_000.0)]), _links(("I1", "O1", 1.0)), None, 5)
    fut = future_billing_by_horizon(rows, D("2026-03-24"))
    lines, _ = pool_order_lines(_items())
    grid = panel_of_cut(lines, realized_billing(fut, LINE_OF_ITEM), pd.Period("2026-03", "M"), (0, 1))
    assert grid.set_index("HORIZON_K").loc[1, "RATE"] == 1.0
    assert "REAL_SHARE" not in grid.columns


def test_invoice_entered_late_counts_in_the_month_it_was_entered():
    """Posted on 27 February and entered on 26 March: it belongs to March, so it is k = 0 of the March cut-off."""
    assert str(assign_cohort_month(pd.Series([D("2026-02-27")]), pd.Series([D("2026-03-26")]), 5)[0]) == "2026-03"
    assert str(assign_cohort_month(pd.Series([D("2026-02-27")]), pd.Series([D("2026-03-04")]), 5)[0]) == "2026-02"
    rows = invoice_order_rows(pd.DataFrame([_invoice(budat="2026-02-27", cpudt="2026-03-26")]), _links(), None, 5)
    assert future_billing_by_horizon(rows, D("2026-03-24"))["HORIZON_K"].tolist() == [0]


def test_reversal_counts_only_once_it_is_known():
    """The reversed invoice has amount 0 and its result is known on the day of the reversal, not before."""
    events = pd.DataFrame([dict(ROOT_INVOICE_KEY="I1", EVENT_TYPE="REVERSED", KNOWN_DATE=D("2026-06-10"))])
    rows = invoice_order_rows(pd.DataFrame([_invoice()]), _links(("I1", "O1", 1.0)), events, 5)
    fut = future_billing_by_horizon(rows, D("2026-03-24")).iloc[0]
    assert (fut["AMOUNT_DC"], fut["GROSS_DC"], fut["KNOWN_DATE"]) == (0.0, 100.0, D("2026-06-10"))


def test_shares_outside_0_1_are_kept_and_add_up():
    """Shares 1.2 from an open order and -0.2 from the rest: layer B 1.2, layer C -0.2, total 1."""
    rows = invoice_order_rows(pd.DataFrame([_invoice()]), _links(("I1", "O1", 1.2)), None, 5)
    fut = future_billing_by_horizon(rows, D("2026-03-24"))
    out = cycle_billing_of_cut(fut, LINE_OF_ITEM, D("2026-03-24"), pd.Period("2026-03", "M")).set_index("IN_B")["AMOUNT_DC"]
    assert out[True] == pytest.approx(120.0) and out[False] == pytest.approx(-20.0)


def test_lines_use_shares_and_keep_missing_dates():
    """Delivered and confirmed parts are averages; a missing delivery date stays missing; days are bounded."""
    items = pd.concat([
        _items(VBELN="O1", DELIVERED_SHARE=1.0, OPEN_EUR=100_000.0, EDATU_T0=pd.NaT),
        _items(VBELN="O2", DELIVERED_SHARE=0.0, OPEN_EUR=300_000.0, EDATU_T0=pd.NaT),
    ])
    line = pool_order_lines(items)[0].iloc[0]
    assert line["DELIVERED_SHARE"] == pytest.approx(0.25) and line["CONFIRMED_SHARE"] == 0.5
    assert np.isnan(line["DAYS_TO_EDATU_W"]) and np.isnan(line["EDATU_DAY_W"])
    assert pool_order_lines(_items(EDATU_T0=D("2028-01-01")))[0].iloc[0]["DAYS_TO_EDATU_W"] == 365.0


def test_snapshot_without_shares_is_an_error_that_names_the_date():
    """An old snapshot has to be reloaded; it is not filled with zeros."""
    with pytest.raises(ValueError, match="2026-03-24"):
        pool_order_lines(_items(DELIVERED_SHARE=np.nan))


def test_small_payers_share_a_line():
    """Below the threshold over all currencies the payer goes to the small-customer line."""
    frame = pd.DataFrame(dict(ORIGIN=1, PAYER=["A", "A", "B"], OPEN_EUR=[60_000.0, 50_000.0, 99_999.0]))
    assert pool_small_payers(frame, 100_000.0).tolist() == ["A", "A", "SMALL_CUSTOMERS"]


def test_main_attribute_tie_is_alphabetical():
    """Two payment terms with the same open value: the first one alphabetically."""
    items = pd.concat([_items(VBELN="O1", ZTERM="Z9"), _items(VBELN="O2", ZTERM="Z1")])
    assert pool_order_lines(items)[0].iloc[0]["ZTERM_MAIN"] == "Z1"


def _cuts(*months) -> dict:
    """Cut-offs on day 24."""
    return {pd.Period(m, "M"): D(f"{m}-24") for m in months}


def test_snapshot_must_be_of_the_cut_off_day():
    """A snapshot two days later does not replace the missing one of the current cycle."""
    kw = dict(horizons=(0, 1), min_payer_eur=100_000.0, as_of_lag_days=5)
    with pytest.raises(RuntimeError, match="No open-order snapshot of the cut-off day 2026-03-24"):
        build_snapshot_panel_and_billing(_items(origin="2026-03-26"), pd.DataFrame([_invoice()]), _links(), None, _cuts("2026-03"), **kw)


def test_missing_past_snapshots_stop_the_cycle_when_fewer_than_three_are_left():
    """Two past snapshots of four: the recent average of layer C needs three."""
    months = ("2025-11", "2025-12", "2026-01", "2026-02", "2026-03")
    snaps = pd.concat([_items(origin=f"{m}-24") for m in ("2025-11", "2025-12", "2026-03")])
    kw = dict(horizons=(0, 1), min_payer_eur=100_000.0, as_of_lag_days=5)
    with pytest.raises(RuntimeError, match="Only 2 past cut-offs"):
        build_snapshot_panel_and_billing(snaps, pd.DataFrame([_invoice()]), _links(), None, _cuts(*months), **kw)
    more = pd.concat([snaps, _items(origin="2026-01-24")])
    panel = build_snapshot_panel_and_billing(more, pd.DataFrame([_invoice()]), _links(), None, _cuts(*months), **kw)[0]
    assert panel["ORIGIN"].nunique() == 4


def test_etl_delivered_and_confirmed_parts():
    """Order of 10 units, 2 invoiced, 6 delivered, 5 confirmed: both parts are 0.5."""
    order = dict(VBELN="O1", POSNR="10", ITEM_CREATED_DT=D("2026-03-01"), ABGRU="", KWMENG=10.0, GROSS_DC=100.0, WAERK="EUR", FAKSK="",
                 FAKSP="", LIFSK="", VDATU_DT=D("2026-04-10"), PAYER="P1", VKORG="ORG1", AUART="T1", ZTERM="Z1")
    hist = OrderHistory(
        items=pd.DataFrame([order]),
        vbep=pd.DataFrame([dict(VBELN="O1", POSNR="10", ETENR="1", EDATU_DT=D("2026-04-10"), WMENG=10.0, BMENG=5.0, LIFSP="")]),
        vbfa_billing=pd.DataFrame([dict(VBELN="O1", POSNR="10", DOC_S="B1", VBTYP_N="M", NET_QTY=2.0, BUDAT_DT=D("2026-03-10"),
                                        CPUDT_DT=D("2026-03-10"), VF_ERDAT=D("2026-03-10"))]),
        vbfa_delivery=pd.DataFrame([dict(VBELN="O1", POSNR="10", DOC_S="L1", RFMNG=6.0, GI_DT=D("2026-03-12"))]),
        cdpos=pd.DataFrame(columns=["UDATE_DT", "VBELN", "POSNR", "TABNAME", "FNAME", "VALUE_OLD", "VALUE_NEW", "ETENR"]),
        invoice_order_links=pd.DataFrame(),
        fx_invoices=pd.DataFrame(columns=["BUDAT", "CPUDT", "WAERS", "WRBTR", "DMBTR"]),
    )
    out = reconstruct_open_orders(hist, D("2026-03-24"), fbl5n_mode=True, use_cdpos=False).iloc[0]
    assert out["DELIVERED_SHARE"] == pytest.approx(0.5) and out["CONFIRMED_SHARE"] == pytest.approx(0.5)


def test_lag_days_come_from_the_frozen_parameters():
    """The observation lag of the invoices is part of the frozen parameters."""
    assert load_forecast_config().as_of_lag_days == 5
