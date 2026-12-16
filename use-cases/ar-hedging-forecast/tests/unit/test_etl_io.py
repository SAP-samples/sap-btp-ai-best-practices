"""Reading of the raw extracts, bulk writing, the load log and the data controls of the reference ETL.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_etl_io.py -q
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import text

from app.forecasting import hana_sources
from app.forecasting.hana_sources import fetch_load_log
from bdc_etl_reference import csv_io, steps
from bdc_etl_reference.build_data_products import run_build_data_products
from bdc_etl_reference.config import EtlConfig
from bdc_etl_reference.database import ensure_tables, get_engine, read_table
from bdc_etl_reference.fi_bank.controls import cash_deficit_control, cash_reconciliation, payment_adjustments_control
from bdc_etl_reference.fi_bank.loader import group_credits
from bdc_etl_reference.load_log import LoadLog
from bdc_etl_reference.row_filters import any_of, none_of, one_of
from bdc_etl_reference.table_writer import bulk_write_table

D = pd.Timestamp
ROWS = pd.DataFrame(
    {
        "BUKRS": ["DEMO", "demo ", "OTHR", "DEMO", "DEMO", "DEMO"],
        "BLART": ["RV", " rv", "RV", "DZ", "", "RV"],
        "WAERS": ["EUR", "GBP", "GBP", "GBP", "USD", ""],
        "BELNR": ["1", "2", "3", "4", "5", "6"],
    }
)


@pytest.fixture()
def extract(tmp_path) -> Path:
    """Folder with one raw table."""
    (tmp_path / "BKPF").mkdir()
    ROWS.to_csv(tmp_path / "BKPF" / "BKPF.csv", index=False)
    return tmp_path


FILTERS = {
    "one value": (one_of("BLART", "RV"),),
    "none of": (none_of("WAERS", "EUR"),),
    "empty cells": (none_of("WAERS", "EUR"), none_of("WAERS", "")),
    "or": (any_of(one_of("BLART", "DZ"), one_of("WAERS", "USD")), one_of("BUKRS", "DEMO")),
}


@pytest.mark.parametrize("name", FILTERS)
def test_duckdb_and_pandas_keep_the_same_rows(extract, monkeypatch, name):
    """The same filter gives the same rows with both readers, also when the filter column is not returned."""
    pytest.importorskip("duckdb")
    args = dict(usecols={"BELNR"}, company_code="DEMO", where=FILTERS[name], as_none=False)
    fast = csv_io.read_sap_table_filtered(extract, "BKPF", **args)
    monkeypatch.setattr(csv_io, "_duckdb", None)
    slow = csv_io.read_sap_table_filtered(extract, "BKPF", **args)
    assert sorted(fast["BELNR"]) == sorted(slow["BELNR"]) and list(fast.columns) == list(slow.columns) == ["BELNR"]


def test_duckdb_failure_is_reported_and_keeps_the_filter(extract, monkeypatch, capsys):
    """When DuckDB cannot read a file the reason is printed and pandas applies the same filter."""
    duckdb = pytest.importorskip("duckdb")

    def broken(*_, **__):
        raise duckdb.InvalidInputException("bad quote in line 7")

    monkeypatch.setattr(csv_io, "_read_with_duckdb", broken)
    out = csv_io.read_sap_table_filtered(extract, "BKPF", usecols={"BELNR"}, where=(one_of("BLART", "DZ"),))
    assert out["BELNR"].tolist() == ["4"] and "bad quote in line 7" in capsys.readouterr().out


def test_bulk_write_keeps_types_and_replaces_one_company():
    """Dates, amounts, yes / no values and missing cells; replacing touches one company only."""
    frame = pd.DataFrame(
        {
            "ITEM_KEY": ["a", "b", "c"], "ROOT_INVOICE_KEY": ["a", "b", "c"], "COMPANY_CODE": "DEMO", "CUSTOMER_ID": "C1", "CURRENCY": "EUR",
            "POSTING_DATE": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]), "ENTRY_DATE": "2026-01-05",
            "CLEARING_DATE": pd.to_datetime(["2026-02-01", None, None]), "AMOUNT_DC": [1.25, 2, 3], "AMOUNT_LC": [1.5, 2.5, 3.5],
            "ITEM_ROLE": "ROOT", "IS_REVERSED": [True, False, False], "IN_WINDOW": [True, True, False], "SALES_ORG": ["S1", None, ""],
        }
    )
    with get_engine().begin() as conn:
        ensure_tables(conn)
        other = frame.assign(COMPANY_CODE="OTHR", ITEM_KEY=["x", "y", "z"])
        assert bulk_write_table(conn, "ARCF_DP_INVOICE", other, progress=False, chunk_rows=2) == 3
        for _ in range(2):
            bulk_write_table(conn, "ARCF_DP_INVOICE", frame, company_code="DEMO", replace=True, progress=False, chunk_rows=2)
        with pytest.raises(ValueError, match="company code is needed"):
            bulk_write_table(conn, "ARCF_DP_INVOICE", frame, replace=True, progress=False)
    stored = read_table("ARCF_DP_INVOICE", "DEMO", "ITEM_KEY")
    assert len(stored) == len(read_table("ARCF_DP_INVOICE", "OTHR", "ITEM_KEY")) == 3
    assert stored["POSTING_DATE"].tolist() == ["2026-01-05", "2026-01-06", "2026-01-07"]
    assert stored["CLEARING_DATE"].isna().tolist() == [False, True, True] and stored["AMOUNT_DC"].tolist() == [1.25, 2.0, 3.0]
    assert stored["IS_REVERSED"].tolist() == [1, 0, 0] and stored["SALES_ORG"].isna().tolist() == [False, True, False]


def test_credits_are_grouped_without_changing_the_totals():
    """One row per invoice and date; the sum of the rounded credits is kept."""
    credits = pd.DataFrame(
        {
            "ROOT_INVOICE_KEY": ["a", "a", "a", "b", "b"],
            "KNOWN_DATE": [D("2026-01-01"), D("2026-01-01"), D("2026-02-01"), D("2026-01-01"), pd.NaT],
            "CREDIT_AMOUNT_DC": [1.004, 2.004, 3.0, 4.0, 9.0], "CREDIT_AMOUNT_LC": [1.0, 2.0, 3.0, 4.0, 9.0],
        }
    )
    out = group_credits(credits, "DEMO")
    assert out["ROOT_INVOICE_KEY"].tolist() == ["a", "a", "b"] and out["CREDIT_AMOUNT_DC"].tolist() == [3.0, 3.0, 4.0]
    assert out["ALLOC_ID"].is_unique


def test_blocks_of_tuples_give_the_same_table(monkeypatch):
    """Reading in blocks gives the table that one dictionary per row gave, also with columns that start empty."""
    with get_engine().begin() as conn:
        conn.execute(text("CREATE TABLE T (K TEXT, A REAL, B INTEGER, C TEXT, E TEXT)"))
        conn.execute(
            text("INSERT INTO T VALUES (:k, :a, :b, :c, NULL)"),
            [dict(k=f"{i:02d}", a=None if i < 4 else i / 3, b=i, c=None if i < 4 else f"x{i % 2}") for i in range(11)],
        )
    monkeypatch.setattr(hana_sources, "READ_BLOCK_ROWS", 3)
    with get_engine().connect() as conn:
        rows = conn.execute(text("SELECT * FROM T ORDER BY K")).mappings().all()
        blocks = hana_sources._read_frame(conn, "SELECT * FROM T ORDER BY K", {})
        empty = hana_sources._read_frame(conn, "SELECT * FROM T WHERE K = :k", {"k": "none"})
    pd.testing.assert_frame_equal(blocks, pd.DataFrame([{k.lower(): v for k, v in r.items()} for r in rows]))
    assert empty.empty and list(empty.columns) == []


def test_load_log_of_an_interrupted_load():
    """Before any write the load is rejected; afterwards the step failed and the next ones did not run."""
    early = LoadLog("DEMO", ["fi", "sd"])
    assert set(fetch_load_log("DEMO")["STATUS"]) == {"PENDING"}
    early.begin("fi")
    early.fail("fi")
    late = LoadLog("DEMO", ["fi", "sd", "fx"])
    late.begin("fi")
    late.wrote = True
    late.complete("fi", 10, "2026-08-31")
    late.begin("sd")
    late.fail("sd")
    log = fetch_load_log("DEMO")
    assert set(log.loc[log["LOAD_ID"] == early.load_id, "STATUS"]) == {"REJECTED"}
    assert log[log["LOAD_ID"] == late.load_id].set_index("STEP")["STATUS"].to_dict() == {"fi": "COMPLETED", "sd": "FAILED", "fx": "NOT_RUN"}


def test_failed_control_stops_before_writing(tmp_path, monkeypatch):
    """Strict by default: a failed control leaves the tables untouched and the load is rejected."""
    from bdc_etl_reference.fi_bank.controls import ControlResult
    from tests.unit.test_bdc_etl_end_to_end import _create_synthetic_raw_extracts

    paths = _create_synthetic_raw_extracts(tmp_path / "raw", co="DEMO")
    real = steps.build_fi_data_products

    def with_failure(raw, config):
        result = real(raw, config)
        result.controls.append(ControlResult("invented control", False, "it failed"))
        return result

    monkeypatch.setattr(steps, "build_fi_data_products", with_failure)
    args = dict(extract_dir=paths["actuals"], calendar_csv=paths["calendar"], steps=["fi"], replace=True)
    with pytest.raises(steps.ControlsFailedError, match="invented control: it failed"):
        run_build_data_products(EtlConfig(company_code="DEMO", period_start="2025-10-01", progress=False), **args)
    assert read_table("ARCF_DP_INVOICE", "DEMO", "ITEM_KEY").empty and set(fetch_load_log("DEMO")["STATUS"]) == {"REJECTED"}
    run_build_data_products(EtlConfig(company_code="DEMO", period_start="2025-10-01", progress=False, strict=False), **args)
    assert not read_table("ARCF_DP_INVOICE", "DEMO", "ITEM_KEY").empty


@pytest.fixture()
def cash():
    """Three bank lines: one matched, one 10 % short, one with more cash than the bank."""
    invoices = pd.DataFrame({"ITEM_KEY": ["i1", "i2", "i3"], "WAERS": ["EUR", "GBP", "USD"]})
    events = pd.DataFrame(
        {
            "ROOT_INVOICE_KEY": ["i1", "i2", "i3"], "ITEM_KEY": ["i1", "i2", "i3"], "EVENT_TYPE": "FULL", "LABEL_SOURCE": "DIRECT",
            "PAID_AMOUNT_DC": [100.0, 90.0, 130.0], "PAID_AMOUNT_LC": [100.0, 90.0, 130.0],
        }
    )
    links = pd.DataFrame(
        {"ITEM_KEY": ["i1", "i2", "i3"], "KUKEY": ["k1", "k2", "k3"], "ESNUM": "1", "VALUT": D("2026-05-10"), "KWBTR": 100.0, "KWAER": ["EUR", "GBP", "USD"]}
    )
    return events, links, invoices


def test_deficit_control_warns_about_bank_money_without_invoice(cash):
    """Only the month and currency that is more than 5 % below the bank is reported, and it does not fail."""
    result = cash_deficit_control(*cash)
    assert result.passed and len(result.warnings) == 1 and "2026-05 GBP" in result.warnings[0] and "10.0%" in result.warnings[0]
    assert cash_deficit_control(*cash, min_gap=50.0).warnings == []


def test_reconciliation_shows_what_explains_the_difference(cash):
    """The failed month comes with the groups of payments behind it."""
    result = cash_reconciliation(*cash, tolerance=0.02)
    assert not result.passed and set(result.details["drivers"]["KWAER"]) == {"GBP", "USD"}
    assert "i3 (130)" in result.details["drivers"].set_index("KWAER").loc["USD", "TOP_INVOICES"]


def test_payment_adjustments_are_reported():
    """Payments cut to zero and money moved by the split."""
    events = pd.DataFrame()
    events.attrs.update(FULL_CLIPPED_N=3, FULL_CLIPPED_LC=1500.0)
    summary = payment_adjustments_control(events, {"CLUSTERS_SCALED": 2, "EVENTS_SCALED": 5, "MOVED_LC": 700.0, "REST_CASH_LC": 600.0, "REST_NONCASH_LC": 100.0}).summary
    assert "3 (1,500 LC)" in summary and "700 LC moved (600 kept as cash, 100 settled without money)" in summary
