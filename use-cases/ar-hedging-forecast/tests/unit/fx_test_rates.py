"""Test-only exchange rates for the offline SQLite database.

The unit tests seed SQLite from the cached forecast files. SQLite has no SAP rate tables, so
the seed would stop with "no exchange rates". This helper writes one rate per currency and cycle
month into ARCF_FX_RATE_MONTHLY, taken from the cached workbook rate file
(``historical_benchmark/fbl5n_fx.csv``), and marks them METHOD = 'TEST_FIXTURE'. In the real app
the rates come from SAP through ``api/scripts/load_fx_rates.py``.
"""

import os
from pathlib import Path

import pandas as pd

from app.db.connection import get_engine
from app.db.schema import ensure_schema
from bdc_etl_reference.fx_rates import SOURCE_DOCUMENT_RATE, write_monthly_rates


def install_test_fx_rates(cache_dir: Path) -> int:
    """Create the schema and write the test rates; return the number of rows written.

    The company code is read from the cached BP input file, the same way the seed reads it.
    """
    bp = pd.read_csv(cache_dir / "historical_benchmark" / "bp_input_ar.csv", dtype=str)
    company_code = os.getenv("COMPANY_CODE") or str(bp["COMPANY_CODE"].dropna().iloc[0])
    fx = pd.read_csv(cache_dir / "historical_benchmark" / "fbl5n_fx.csv", dtype={"CYCLE_MONTH": str})
    frame = pd.DataFrame(
        {
            "CCY": fx["CCY"],
            "LOCAL_CCY": "EUR",
            "MONTH": fx["CYCLE_MONTH"],
            "LOCAL_PER_UNIT": pd.to_numeric(fx["FX_RATE_TO_EUR"], errors="coerce"),
            "METHOD": "TEST_FIXTURE",
            "N_OBS": 0,
        }
    ).dropna(subset=["LOCAL_PER_UNIT"]).drop_duplicates(["CCY", "MONTH"])
    with get_engine().begin() as conn:
        ensure_schema(conn)
        return write_monthly_rates(conn, company_code, SOURCE_DOCUMENT_RATE, frame, "test-fixture")
