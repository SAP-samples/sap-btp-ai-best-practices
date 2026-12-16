"""Unit tests for the SAP exchange-rate rule (app.fx.resolver) and the rate book (app.fx.store).

All rows below are SYNTHETIC test data written for these tests. The rate values are rounded
illustrations, not extract values.

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_fx_resolver.py -q
"""

import pandas as pd
import pytest

from bdc_etl_reference.fx_resolver import (
    convert_one,
    document_rate_to_local,
    monthly_document_rates,
    monthly_rates,
    resolve_rate,
)
from app.fx.store import FxRateBook, FxRateMissing
from bdc_etl_reference.fx_rates import inverted_to_iso, prepare_raw_frame

D = pd.Timestamp


def _tcurf(rows):
    """Synthetic TCURF frame: (KURST, FCURR, TCURR, valid_from, FFACT, TFACT, ABWCT, ABWGA_DATE)."""
    return pd.DataFrame(rows, columns=["KURST", "FCURR", "TCURR", "EFFECTIVE_DATE", "FFACT", "TFACT", "ABWCT", "ABWGA_DATE"])


def _tcurr(rows):
    """Synthetic TCURR frame: (KURST, FCURR, TCURR, valid_from, UKURS)."""
    return pd.DataFrame(rows, columns=["KURST", "FCURR", "TCURR", "EFFECTIVE_DATE", "UKURS"])


def test_alternative_rate_type_redirect_ignores_base_rates():
    """The M entry points to ALT, so the ALT rate is used even when an M rate exists."""
    tcurf = _tcurf([("M", "GBP", "EUR", D("2004-01-01"), 1, 1, "ALT", pd.NaT)])
    tcurr = _tcurr([("M", "GBP", "EUR", D("2026-07-01"), 2.0), ("ALT", "GBP", "EUR", D("2026-07-01"), -0.86271)])
    r = resolve_rate(tcurf, tcurr, {}, "M", "GBP", "EUR", D("2026-07-15"))
    assert r.effective_rate_type == "ALT"
    assert r.method == "DIRECT_PAIR"
    assert r.value == pytest.approx(1 / 0.86271)


def test_ratio_of_effective_type_is_applied():
    """100 DKK = 13.38 EUR under the alternative type's 100:1 ratio."""
    tcurf = _tcurf([
        ("M", "DKK", "EUR", D("2004-01-01"), 100, 1, "ALT", pd.NaT),
        ("ALT", "DKK", "EUR", D("2004-01-01"), 100, 1, None, pd.NaT),
    ])
    tcurr = _tcurr([("ALT", "DKK", "EUR", D("2026-07-01"), 13.38)])
    r = resolve_rate(tcurf, tcurr, {}, "M", "DKK", "EUR", D("2026-07-02"))
    assert r.value == pytest.approx(0.1338)


def test_indirect_quotation_uses_ratios_of_the_reverse_pair():
    """Same structure as the DEMO extract of 2026-12-01 (values are the July 2026 CHF row).

    M redirects to ALT; the pair CHF -> EUR has ratios 100:1, the reverse pair EUR -> CHF 1:1,
    and the TCURR row is an indirect quotation (-0.92219 = CHF per 1 EUR). The rate SAP posted
    on the invoices is 1 / 0.92219 = 1.084375 EUR per CHF, so the 1:1 ratio of the reverse pair
    applies. The 100:1 ratio of the pair itself would give one hundredth of that.
    """
    tcurf = _tcurf([
        ("M", "CHF", "EUR", D("2004-01-01"), 100, 1, "ALT", pd.NaT),
        ("M", "EUR", "CHF", D("2004-01-01"), 1, 1, "ALT", pd.NaT),
        ("ALT", "CHF", "EUR", D("1800-01-01"), 100, 1, None, pd.NaT),
        ("ALT", "EUR", "CHF", D("1800-01-01"), 1, 1, None, pd.NaT),
    ])
    tcurr = _tcurr([("ALT", "CHF", "EUR", D("2026-07-01"), -0.92219)])
    r = resolve_rate(tcurf, tcurr, {}, "M", "CHF", "EUR", D("2026-07-15"))
    assert r.method == "DIRECT_PAIR"
    assert r.value == pytest.approx(1.084375, rel=1e-6)


def test_indirect_quotation_with_ratio_on_the_reverse_pair():
    """A 1:100 ratio on the reverse pair is applied: 1 EUR = 7.47 x 100 XYZ -> 1 XYZ = 1/747 EUR."""
    tcurf = _tcurf([
        ("M", "XYZ", "EUR", D("2004-01-01"), 1, 1, None, pd.NaT),
        ("M", "EUR", "XYZ", D("2004-01-01"), 1, 100, None, pd.NaT),
    ])
    tcurr = _tcurr([("M", "XYZ", "EUR", D("2026-07-01"), -7.47)])
    r = resolve_rate(tcurf, tcurr, {}, "M", "XYZ", "EUR", D("2026-07-15"))
    assert r.value == pytest.approx(1 / 747)


def test_inversion_only_when_allowed():
    """Without a DKK->EUR row the EUR->DKK row is inverted only when TCURV.XINVR allows it."""
    tcurf = _tcurf([("M", "DKK", "EUR", D("2004-01-01"), 1, 1, "ALT", pd.NaT)])
    tcurr = _tcurr([("ALT", "EUR", "DKK", D("2026-07-01"), 7.47)])
    allowed = resolve_rate(tcurf, tcurr, {"ALT": True}, "M", "DKK", "EUR", D("2026-07-10"))
    assert allowed.method == "INVERTED_PAIR"
    assert allowed.value == pytest.approx(1 / 7.47)
    blocked = resolve_rate(tcurf, tcurr, {"ALT": False}, "M", "DKK", "EUR", D("2026-07-10"))
    assert blocked.method == "MISSING" and blocked.value is None


def test_alternative_not_yet_valid_keeps_base_type():
    """ABWGA after the translation date: the base type's own rate is used."""
    tcurf = _tcurf([("M", "SEK", "EUR", D("2004-01-01"), 1, 1, "ALT", D("2027-01-01"))])
    tcurr = _tcurr([("M", "SEK", "EUR", D("2026-07-01"), 0.09)])
    r = resolve_rate(tcurf, tcurr, {}, "M", "SEK", "EUR", D("2026-07-10"))
    assert r.effective_rate_type == "M" and r.value == pytest.approx(0.09)


def test_monthly_rate_is_the_rate_in_force_on_most_days():
    """A new rate from the 20th of a 31-day month covers 12 days, so the earlier one wins."""
    tcurf = _tcurf([("M", "GBP", "EUR", D("2004-01-01"), 1, 1, None, pd.NaT)])
    tcurr = _tcurr([("M", "GBP", "EUR", D("2026-06-25"), 1.15), ("M", "GBP", "EUR", D("2026-07-20"), 1.17)])
    out = monthly_rates(tcurf, tcurr, {}, "M", ["GBP"], "EUR", D("2026-07-01"), D("2026-07-31"))
    row = out.iloc[0]
    assert row["MONTH"] == "2026-07"
    assert row["LOCAL_PER_UNIT"] == pytest.approx(1.15)
    assert row["N_DAYS"] == 19


def test_month_without_rate_is_reported_missing():
    """No rate at all in the month gives NaN and METHOD = MISSING."""
    tcurf = _tcurf([("M", "NOK", "EUR", D("2004-01-01"), 1, 1, None, pd.NaT)])
    out = monthly_rates(tcurf, _tcurr([]), {}, "M", ["NOK"], "EUR", D("2026-07-01"), D("2026-07-31"))
    assert pd.isna(out.iloc[0]["LOCAL_PER_UNIT"]) and out.iloc[0]["METHOD"] == "MISSING"


def test_quotation_helpers():
    """Direct and indirect quotations, and the document rate sign convention."""
    assert convert_one(13.38, 100, 1) == pytest.approx(0.1338)
    assert convert_one(-0.86271, 1, 1) == pytest.approx(1 / 0.86271)
    assert document_rate_to_local(-7.47279) == pytest.approx(1 / 7.47279)
    assert document_rate_to_local(1.16) == pytest.approx(1.16)
    with pytest.raises(ValueError):
        convert_one(0, 1, 1)


def test_monthly_document_rate_takes_most_frequent_value():
    """The most frequent KURSF of the month is the document rate."""
    counts = pd.DataFrame(
        [("GBP", "EUR", "2026-07", -0.86271, 90), ("GBP", "EUR", "2026-07", -0.86693, 10)],
        columns=["CCY", "LOCAL_CCY", "MONTH", "KURSF", "N_DOCS"],
    )
    out = monthly_document_rates(counts)
    assert out.iloc[0]["LOCAL_PER_UNIT"] == pytest.approx(1 / 0.86271)
    assert out.iloc[0]["SHARE_DOCS"] == pytest.approx(0.9)


def test_rate_book_prefers_rate_tables_and_carries_forward():
    """SAP_RATE_TABLE wins over DOCUMENT_RATE; a gap is carried forward; too old raises."""
    rows = pd.DataFrame(
        [("GBP", "2026-06", "DOCUMENT_RATE", 1.10), ("GBP", "2026-06", "SAP_RATE_TABLE", 1.15)],
        columns=["CCY", "MONTH", "SOURCE", "LOCAL_PER_UNIT"],
    )
    book = FxRateBook(rows, local_ccy="EUR", max_carry_months=2)
    exact = book.rate("GBP", "2026-06")
    assert exact.value == pytest.approx(1.15) and exact.source == "SAP_RATE_TABLE" and exact.exact
    carried = book.rate("GBP", "2026-08")
    assert carried.month_used == "2026-06" and not carried.exact
    assert book.rate("EUR", "2026-08").value == 1.0
    with pytest.raises(FxRateMissing):
        book.rate("GBP", "2026-09")


def test_prepare_raw_frame_derives_effective_date():
    """GDATU is inverted; unknown extract columns are dropped, missing ones become empty."""
    raw = pd.DataFrame({"mandt": ["500"], "kurst": ["ALT"], "fcurr": ["GBP"], "tcurr": ["EUR"],
                        "gdatu": ["79739298"], "ukurs": ["-0.86271"], "hvr_rowid": ["x"]})
    out = prepare_raw_frame("TCURR", raw, "batch-1")
    assert inverted_to_iso("79739298") == "2026-07-01"
    assert out.iloc[0]["EFFECTIVE_DATE"] == "2026-07-01"
    assert out.iloc[0]["FFACT"] is None
    assert "HVR_ROWID" not in out.columns
