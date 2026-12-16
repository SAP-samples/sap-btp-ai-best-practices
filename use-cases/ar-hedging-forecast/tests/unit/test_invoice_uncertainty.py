"""Unit tests of the AI invoice postings range: deviation, variance shares, past frame and stored columns.

Run (repository root):
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_invoice_uncertainty.py -q
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from app.forecasting.calibration import PAST_COLUMNS, build_invoice_past_frame
from app.forecasting.invoice_bands import calibrate_invoice_lines, invoice_line_fields
from app.forecasting.invoice_uncertainty import INV_SD_COLUMNS, propagate_invoice_uncertainty
from app.forecasting.uncertainty import compute_invoice_variance_shares, derive_invoice_confidence
from app.forecasting.volume_uncertainty import B_SD_COLUMNS, C0_SD_COLUMNS, PLAN_ACTIVE, PLAN_CAPPED, PLAN_SD_COLUMNS

CYCLE = "2026-10"
NOV, DEC = pd.Period("2026-11", "M"), pd.Period("2026-12", "M")


def _b_line_sd(rows):
    """Layer B deviations: (line, pooled payer, currency, issue month, sd)."""
    return pd.DataFrame(
        [{"LINE_B": l, "PAYER_POOLED": p, "WAERS": c, "ISSUE_MONTH": m, "IND_SD_DC": sd, "IND_SD_EUR": sd} for l, p, c, m, sd in rows],
        columns=B_SD_COLUMNS,
    )


def _plan_sd(rows):
    """Plan deviations: (organisation, issue month, regime, sd in EUR)."""
    return pd.DataFrame(
        [
            {"SALES_ORG": o, "HORIZON_K": 1, "ISSUE_MONTH": m, "REGIME": r, "N_ORG_MONTHS": 12, "RATIO_V_HAT": 0.02, "PLAN_I_SD_EUR": sd}
            for o, m, r, sd in rows
        ],
        columns=PLAN_SD_COLUMNS,
    )


def _c_rows(rows):
    """Layer C rows: (organisation, payer, currency, issue month, amount)."""
    return pd.DataFrame(
        [{"SALES_ORG": o, "PAYER": p, "WAERS": c, "ISSUE_MONTH": m, "AMOUNT_DC": a, "AMOUNT_EUR": a} for o, p, c, m, a in rows],
        columns=["SALES_ORG", "PAYER", "WAERS", "ISSUE_MONTH", "AMOUNT_DC", "AMOUNT_EUR"],
    )


def _c0_sd(rows):
    """Recent-average deviations: (organisation, currency, issue month, sd)."""
    return pd.DataFrame(
        [
            {"SALES_ORG": o, "WAERS": c, "HORIZON_K": 1, "ISSUE_MONTH": m, "N_VAR_CYCLES": 12, "C0_MEAN_DC": 0.0, "C0_MEAN_EUR": 0.0,
             "C0_SD_DC": sd, "C0_SD_EUR": sd}
            for o, c, m, sd in rows
        ],
        columns=C0_SD_COLUMNS,
    )


EMPTY_B_ORG = pd.DataFrame(columns=["SALES_ORG", "PAYER", "WAERS", "ISSUE_MONTH", "B_DC", "B_EUR"])


def _run(b_line_sd=None, plan_sd=None, c_rows=None, c0_sd=None, currencies=("EUR",)):
    """Call propagate_invoice_uncertainty for November and December 2026."""
    return propagate_invoice_uncertainty(
        cut_cycle=CYCLE, target_months=[NOV, DEC],
        b_line_sd=b_line_sd if b_line_sd is not None else _b_line_sd([]),
        c_rows=c_rows if c_rows is not None else _c_rows([]),
        b_org=EMPTY_B_ORG,
        c0_sd=c0_sd if c0_sd is not None else _c0_sd([]),
        plan_sd=plan_sd if plan_sd is not None else _plan_sd([]),
        currencies=list(currencies),
    )


def _cell(out, month, ccy="EUR"):
    """Row of one month and currency."""
    return out[(out["TARGET_MONTH"] == str(month)) & (out["CCY"] == ccy)].iloc[0]


def test_docstring_example_quadrature_and_shares():
    """Two independent order lines and one plan block combine in quadrature (40k, 30k, 90k -> 103k)."""
    out = _run(
        b_line_sd=_b_line_sd([("L1", "P1", "EUR", "2026-11", 40_000.0), ("L2", "P2", "EUR", "2026-11", 30_000.0)]),
        plan_sd=_plan_sd([("ORG1", "2026-11", PLAN_ACTIVE, 90_000.0)]),
        c_rows=_c_rows([("ORG1", "P3", "EUR", "2026-11", 1_000_000.0)]),
    )
    row = _cell(out, NOV)
    assert row["INV_VOL_B_SD_DC"] == pytest.approx(50_000.0)
    assert row["INV_PLAN_SD_DC"] == pytest.approx(90_000.0)
    assert row["INV_C0_SD_DC"] == pytest.approx(0.0)
    assert row["INV_TOT_SD_DC"] == pytest.approx(math.sqrt(40_000**2 + 30_000**2 + 90_000**2))
    shares = compute_invoice_variance_shares(row["INV_VOL_B_SD_DC"], row["INV_PLAN_SD_DC"], row["INV_C0_SD_DC"])
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-3)
    assert shares["inv_share_var_b"] == pytest.approx(0.2358, abs=1e-3)


def test_payers_of_one_order_line_move_together():
    """Pooled payers of the same layer B line are added up, not combined in quadrature."""
    out = _run(b_line_sd=_b_line_sd([("L1", "P1", "EUR", "2026-11", 20_000.0), ("L1", "P2", "EUR", "2026-11", 20_000.0)]))
    assert _cell(out, NOV)["INV_VOL_B_SD_DC"] == pytest.approx(40_000.0)


def test_block_counts_only_in_its_issue_month():
    """An invoice block of November adds nothing to December (no payment timing for invoices)."""
    out = _run(b_line_sd=_b_line_sd([("L1", "P1", "EUR", "2026-11", 10_000.0)]))
    assert _cell(out, NOV)["INV_TOT_SD_DC"] == pytest.approx(10_000.0)
    assert _cell(out, DEC)["INV_TOT_SD_DC"] == pytest.approx(0.0)


@pytest.mark.parametrize("regime", [PLAN_ACTIVE, PLAN_CAPPED])
def test_recent_average_skipped_when_the_organisation_has_a_plan(regime):
    """The recent average (C0) is not added for organisation-months covered by a plan (no double count)."""
    out = _run(
        plan_sd=_plan_sd([("ORG1", "2026-11", regime, 0.0)]),
        c0_sd=_c0_sd([("ORG1", "EUR", "2026-11", 25_000.0), ("ORG2", "EUR", "2026-11", 7_000.0)]),
    )
    assert _cell(out, NOV)["INV_C0_SD_DC"] == pytest.approx(7_000.0)


def test_plan_split_over_currencies_of_the_organisation():
    """The plan deviation of an organisation is split by the EUR weight of each currency."""
    out = _run(
        plan_sd=_plan_sd([("ORG1", "2026-11", PLAN_ACTIVE, 100_000.0)]),
        c_rows=_c_rows([("ORG1", "P1", "EUR", "2026-11", 750_000.0), ("ORG1", "P2", "GBP", "2026-11", 250_000.0)]),
        currencies=("EUR", "GBP"),
    )
    assert _cell(out, NOV, "EUR")["INV_PLAN_SD_DC"] == pytest.approx(75_000.0)
    assert _cell(out, NOV, "GBP")["INV_PLAN_SD_DC"] == pytest.approx(25_000.0)


def test_no_inputs_gives_zero_not_an_error():
    """Without blocks every cell is 0 and the shares are all 0."""
    out = _run()
    assert list(out.columns) == INV_SD_COLUMNS
    assert (out["INV_TOT_SD_DC"] == 0.0).all()
    assert set(compute_invoice_variance_shares(0.0, 0.0, 0.0).values()) == {0.0}


def test_invoice_past_frame_keeps_only_closed_lines_with_a_deviation():
    """Lines without stored invoice deviation or of open months are left out; a closed month without invoices is 0."""
    lines = [
        {"origin_cycle": "2026-08", "target_month": "2026-09", "horizon": 1, "currency": "EUR", "ai_invoices_dc": 100.0, "inv_ind_sd_dc": 10.0},
        {"origin_cycle": "2026-08", "target_month": "2026-09", "horizon": 1, "currency": "GBP", "ai_invoices_dc": 50.0, "inv_ind_sd_dc": 5.0},
        {"origin_cycle": "2026-08", "target_month": "2026-09", "horizon": 1, "currency": "CHF", "ai_invoices_dc": 70.0, "inv_ind_sd_dc": None},
        {"origin_cycle": "2026-08", "target_month": "2026-12", "horizon": 4, "currency": "EUR", "ai_invoices_dc": 90.0, "inv_ind_sd_dc": 9.0},
    ]
    past = build_invoice_past_frame(lines, {("2026-09", "EUR"): 120.0}, ["2026-09"])
    assert list(past.columns) == PAST_COLUMNS
    assert len(past) == 2
    eur = past[past["SEGMENT"] == "EUR"].iloc[0]
    assert (eur["FORECAST"], eur["ACTUAL"], eur["IND_SD"]) == (100.0, 120.0, 10.0)
    assert past[past["SEGMENT"] == "GBP"].iloc[0]["ACTUAL"] == 0.0


def test_calibrated_band_without_past_uses_the_default_width():
    """With no past forecast the band uses the prior k and contains the forecast."""
    lines = pd.DataFrame(
        [
            {"H": 1, "TARGET_MONTH": "2026-11", "CCY": "EUR", "INVOICES_DC": 1_000_000.0, "INV_IND_SD": 100_000.0},
            {"H": 1, "TARGET_MONTH": "2026-11", "CCY": "GBP", "INVOICES_DC": None, "INV_IND_SD": None},
        ]
    )
    bands = calibrate_invoice_lines(lines, build_invoice_past_frame([], {}, []), origin_cycle=CYCLE, method="rms_student_t")
    assert set(bands) == {(1, "EUR")}
    band = bands[(1, "EUR")]
    assert band["K_SOURCE"] == "PRIOR"
    assert band["P10"] < 1_000_000.0 < band["P90"]
    fields = invoice_line_fields(1_000_000.0, 100_000.0, {"inv_share_var_b": 1.0, "inv_share_var_plan": 0.0, "inv_share_var_c0": 0.0}, band)
    assert fields["inv_p10_dc"] == round(float(band["P10"]), 2)
    assert fields["inv_confidence_tier"] in {"High", "Medium", "Low"}


def test_line_fields_are_empty_without_band():
    """A line without invoice forecast or band stores no range (nothing is invented)."""
    fields = invoice_line_fields(None, None, {}, None)
    assert all(v is None for v in fields.values())


def test_invoice_confidence_thresholds():
    """Same thresholds as cash: 20 % and 35 % of the forecast."""
    assert derive_invoice_confidence(1_000.0, 150.0)[0] == "High"
    assert derive_invoice_confidence(1_000.0, 300.0)[0] == "Medium"
    assert derive_invoice_confidence(1_000.0, 500.0)[0] == "Low"
    assert derive_invoice_confidence(None, None)[0] == "Low"
