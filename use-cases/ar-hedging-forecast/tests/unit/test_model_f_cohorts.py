"""Model F: small payers, month-end curve, reversals and features that do not contain the answer.

Every invoice and payment below is invented to test one rule.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_model_f_cohorts.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.forecasting.cohort_history import MODEL_F_FEATURES, build_cohort_features, build_cohort_history, context_labels
from app.forecasting.config import ForecastConfig
from app.forecasting.model_f import billed_to_cut_eur, combine_cohorts, invoices_to_cash, pool_payers_at_cut, predict_curve_at_cut

D = pd.Timestamp
MONTHS = pd.period_range("2024-10", "2025-12", freq="M")


def _invoice(key, payer="P1", ccy="EUR", budat="2025-06-10", cpudt=None, amount=200_000.0, term="T30") -> dict:
    """One original invoice in EUR value ``amount``."""
    return dict(ROOT_INVOICE_KEY=key, KUNNR=payer, WAERS=ccy, WRBTR=amount, DMBTR=amount, BUDAT=D(budat), CPUDT=D(cpudt or budat),
                ZTERM=term, ITEM_ROLE="ROOT", IN_WINDOW=True)


def _payment(key, day, amount=200_000.0, kind="FULL") -> dict:
    """One bank payment (or reversal) known on its own day."""
    return dict(ROOT_INVOICE_KEY=key, EVENT_TYPE=kind, LABEL_SOURCE="DIRECT" if kind == "FULL" else "REVERSAL", EVENT_DATE=D(day),
                KNOWN_DATE=D(day), PAID_AMOUNT_DC=amount, PAID_AMOUNT_LC=amount)


def _history_data():
    """One invoice per month and payer; P1 and P2 (GBP) pay next month, the small S1 and S2 (GBP) two months later."""
    invoices, events = [], []
    for m in MONTHS:
        for payer, ccy, amount, lag, day in (("P1", "EUR", 200_000.0, 1, 10), ("P2", "GBP", 300_000.0, 1, 12), ("S1", "EUR", 20_000.0, 2, 5), ("S2", "GBP", 10_000.0, 2, 25)):
            key = f"{payer}-{m}"
            invoices.append(_invoice(key, payer, ccy, f"{m}-{day:02d}", amount=amount))
            if m + lag <= MONTHS[-1]:
                events.append(_payment(key, f"{m + lag}-15", amount * (0.5 if payer.startswith("P") else 1.0)))
    return pd.DataFrame(invoices), pd.DataFrame(events)


TERMS = pd.DataFrame([dict(ZTERM="T30", ZTAG1="030")])


def _features(lag_j=1, events_edit=None):
    """Context and query at the end of December 2025 for a cohort of P1 and the small payers in January."""
    invoices, events = _history_data()
    if events_edit is not None:
        events = events_edit(events)
    hist = build_cohort_history(invoices, events, payment_terms=TERMS)
    query = pd.DataFrame([dict(COHORT_M=pd.Period("2026-01", "M"), LINE=line, WAERS=ccy, AMOUNT_DC=1e5, AMOUNT_EUR=1e5)
                          for line, ccy in (("P1", "EUR"), ("SMALL_CUSTOMERS", "EUR"), ("SMALL_CUSTOMERS", "GBP"))])
    return build_cohort_features(hist, query, D("2025-12-31"), lag_j, ForecastConfig())


def test_context_is_described_before_it_was_issued():
    """Past cohorts carry between 1 and 5 lead months (before: always 1) and the answer column is RATE."""
    ctx, _ = _features(lag_j=1)
    assert "RATE" in ctx.columns and "SHARE" not in ctx.columns
    assert ctx["LEAD_MONTHS"].min() >= 1 and ctx["LEAD_MONTHS"].max() <= 5 and ctx["LEAD_MONTHS"].nunique() > 1
    assert set(MODEL_F_FEATURES) <= set(ctx.columns)


def test_past_rate_does_not_contain_the_own_answer():
    """Removing the payment of one cohort changes its answer and leaves its own features as they were."""
    ctx, _ = _features()
    edited, _ = _features(events_edit=lambda e: e[e["ROOT_INVOICE_KEY"] != "P1-2025-06"])
    pick = lambda f: f[(f["LINE"] == "P1") & (f["COHORT_M"] == pd.Period("2025-06", "M"))].iloc[0]
    assert pick(ctx)["RATE"] == pytest.approx(0.5) and pick(edited)["RATE"] == 0.0
    for col in ("PAYER_RATE_PREV3", "CCY_RATE_PREV6", "CCY_TERM_RATE_PREV6"):
        assert pick(ctx)[col] == pytest.approx(pick(edited)[col], nan_ok=True)


def test_small_customer_line_has_its_own_values_per_currency():
    """The small payers in EUR invoice on day 5 and in GBP on day 25; they used to share one value."""
    _, query = _features()
    pooled = query[query["LINE"] == "SMALL_CUSTOMERS"].set_index("WAERS")
    assert pooled.loc["EUR", "EST_ISSUE_DAY"] == pytest.approx(5.0) and pooled.loc["GBP", "EST_ISSUE_DAY"] == pytest.approx(25.0)


def test_reversed_invoice_counts_until_its_reversal_is_known():
    """Half of the cohort is reversed in September: the rate seen in August still has the whole amount."""
    invoices = pd.DataFrame([_invoice("A", budat="2025-06-10"), _invoice("B", budat="2025-06-12")])
    events = pd.DataFrame([_payment("A", "2025-07-15"), _payment("B", "2025-09-20", 0.0, kind="REVERSED")])
    hist = build_cohort_history(invoices, events)
    for seen, rate in (("2025-08-31", 0.5), ("2025-09-30", 1.0)):
        assert context_labels(hist, [pd.Period("2025-06", "M")], 1, D(seen), pd.Period("2025-12", "M"))["RATE"].tolist() == [rate]


def test_tail_history_keeps_month_end_invoices_and_the_whole_month_threshold():
    """Cut-off on day 24: only what was posted or entered after it stays; the payer keeps its line."""
    invoices = pd.DataFrame([
        _invoice("A", budat="2025-06-10", amount=90_000.0), _invoice("B", budat="2025-06-28", amount=20_000.0),
        _invoice("C", budat="2025-06-20", cpudt="2025-06-26", amount=5_000.0),
    ])
    hist = build_cohort_history(invoices, pd.DataFrame(), min_issue_day=24)
    row = hist.line_cohorts.iloc[0]
    assert (row["LINE"], row["AMOUNT_EUR"]) == ("P1", 25_000.0)


def _cohort(payer, month, eur) -> dict:
    """One forecast invoice."""
    return dict(PAYER=payer, WAERS="EUR", ISSUE_MONTH=month, AMOUNT_DC=eur, AMOUNT_EUR=eur)


def test_large_payer_keeps_its_line_in_the_cut_off_month():
    """140,000 EUR already invoiced and 30,000 to come: own line. The same 30,000 in a later month: the small-customer line."""
    roots = pd.DataFrame([_invoice("A", budat="2025-12-10", amount=140_000.0)])
    billed = billed_to_cut_eur(roots, D("2025-12-24"))
    cohorts = pd.DataFrame([_cohort("P1", "2025-12", 30_000.0), _cohort("P1", "2026-01", 30_000.0)])
    assert pool_payers_at_cut(cohorts, D("2025-12-24"), billed, 100_000.0).tolist() == ["P1", "SMALL_CUSTOMERS"]


def _answer(context, query, features, target):
    """Stand-in for SAP-RPT-1: the mean of the context."""
    return pd.DataFrame(dict(PRED=[context[target].mean()] * len(query), LOW=0.1, HIGH=0.6))


def test_curve_keeps_the_pooled_lines_and_shares_stay_bounded():
    """The curve does not pool again: the payer pooled at the cut-off is the one in the curve."""
    invoices, events = _history_data()
    b = pd.DataFrame([_cohort("P1", "2025-12", 30_000.0)])
    c = pd.DataFrame([_cohort("P1", "2026-01", 120_000.0), _cohort("S1", "2026-01", 5_000.0)])
    billed = billed_to_cut_eur(pd.DataFrame([_invoice("X", budat="2025-12-10", amount=140_000.0)]), D("2025-12-24"))
    cohorts, payer_map = combine_cohorts(b, c, D("2025-12-24"), billed, 100_000.0)
    assert payer_map[("S1", "EUR", pd.Period("2026-01", "M"))] == "SMALL_CUSTOMERS"
    curve = predict_curve_at_cut(invoices, events, cohorts, D("2025-12-24"), t052=TERMS, config=ForecastConfig(seeds=(1,)), rpt_regress_fn=_answer)
    assert set(zip(curve["PAYER"], curve["CURVE"])) == {("P1", "TAIL"), ("P1", "FULL"), ("SMALL_CUSTOMERS", "FULL")}
    assert (curve.groupby(["PAYER", "ISSUE_MONTH"])["PRED_SHARE"].sum() <= 1.0 + 1e-9).all()
    cash = invoices_to_cash(cohorts, curve)
    assert cash["CASH_EUR"].sum() <= cohorts["AMOUNT_EUR"].sum()
