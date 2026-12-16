"""Read-only access to the research cache used as the reference of the parity tests.

The research code validated the model and stored, for every past cycle, its inputs, its
intermediate tables and the 7,742 answers of SAP-RPT-1 (one file per request, named after the
SHA-256 of the request). A test that rebuilds the same request with ``api/`` code finds the
answer in that folder; any difference in a text, a decimal or the row order changes the hash and
the request is reported as missing.

The folder holds real customer data and is not in git, so the tests are skipped where it is absent.
Nothing here writes a file, opens a HANA connection or calls AI Core.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.forecasting.rpt_client import SAPRPTClient

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / "demo_predictions" / "research" / "cache"
MULTI = CACHE / "multi_horizon"
BENCH = CACHE / "historical_benchmark"
RPT_DIR = CACHE / "rpt"
PARITY_INPUTS = CACHE / "parity"  # written by build_order_inputs.py
FIRST_CUT_MONTH = "2025-01"
LAST_CUT_MONTH = "2026-10"
PLAN_CYCLES = ("2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-08")


def available() -> bool:
    """True when the research cache is on this machine."""
    return (CACHE / "data_static_roots.parquet").exists() and RPT_DIR.is_dir()


@lru_cache(maxsize=1)
def roots() -> pd.DataFrame:
    """Original customer invoices, one row per invoice."""
    return pd.read_parquet(CACHE / "data_static_roots.parquet")


@lru_cache(maxsize=1)
def events() -> pd.DataFrame:
    """Payment events of the invoices."""
    return pd.read_parquet(CACHE / "data_events.parquet")


@lru_cache(maxsize=1)
def credits() -> pd.DataFrame:
    """Credit notes allocated to the invoices."""
    return pd.read_parquet(CACHE / "data_credits.parquet")


@lru_cache(maxsize=1)
def cutoff_map() -> Dict[pd.Period, pd.Timestamp]:
    """Cut-off date of every past cycle (the eve of the customer's download)."""
    meta = pd.read_csv(BENCH / "fbl5n_meta.csv")
    meta = meta[
        (meta["CYCLE_MONTH"] >= FIRST_CUT_MONTH)
        & (meta["CYCLE_MONTH"] <= LAST_CUT_MONTH)
        & meta["DOWNLOAD_DATE"].notna()
    ]
    return {
        pd.Period(str(r.CYCLE_MONTH), "M"): pd.Timestamp(str(r.DOWNLOAD_DATE)) - pd.Timedelta(days=1)
        for r in meta.itertuples(index=False)
    }


def master_data_dir() -> Optional[Path]:
    """Folder of the raw master data extracts (customer and payment terms), or None."""
    found = sorted((REPO_ROOT / "data").glob("*/actuals/T052/T052.csv"))
    found = [f for f in found if (f.parents[1] / "KNB1" / "KNB1.csv").exists() and f.parents[2].name in _company_codes()]
    return found[0].parents[1] if found else None


def _company_codes() -> set:
    """Company codes of the research cache (first part of the invoice key)."""
    return set(roots()["ROOT_INVOICE_KEY"].iloc[:1].astype(str).str.split("-").str[0])


@lru_cache(maxsize=1)
def customer_terms() -> pd.DataFrame:
    """Payment terms of the customer master."""
    return _read_master("KNB1", ["KUNNR", "ZTERM"])


@lru_cache(maxsize=1)
def payment_terms() -> pd.DataFrame:
    """Payment terms master."""
    return _read_master("T052", ["ZTERM", "ZTAGG", "ZDART", "ZFAEL", "ZMONA", "ZTAG1", "ZTAG2", "ZTAG3", "ZSTG1", "ZSMN1"])


def _read_master(table: str, columns: List[str]) -> pd.DataFrame:
    """Read columns of a raw extract as text."""
    path = master_data_dir() / table / f"{table}.csv"
    df = pd.read_csv(path, dtype=str, escapechar="\\", keep_default_na=False, usecols=lambda c: c.upper() in columns)
    return df.rename(columns=str.upper)


def cuts_up_to(cycle: str) -> Dict[pd.Period, pd.Timestamp]:
    """Cut-off dates known when ``cycle`` was forecast."""
    return {m: ts for m, ts in cutoff_map().items() if m <= pd.Period(cycle, "M")}


def _stored_answer(request_hash: str) -> Optional[Dict[str, Any]]:
    """Answer stored for a request, or None."""
    path = RPT_DIR / f"{request_hash}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes())) if path.exists() else None


def _refuse_write(*_args: Any) -> None:
    """The parity tests never store an answer."""
    raise AssertionError("parity tests must not write to the RPT cache")


class ReplayClient(SAPRPTClient):
    """SAP-RPT-1 client that only answers from the research cache and counts what it found."""

    def __init__(self) -> None:
        """Create the client offline, with the research folder as its only source."""
        super().__init__(use_cache=True, offline=True, cache_get=self._lookup, cache_put=_refuse_write)
        self.missing: List[str] = []

    def _lookup(self, request_hash: str) -> Optional[Dict[str, Any]]:
        """Look a request up and remember the hash when it is not there."""
        answer = _stored_answer(request_hash)
        if answer is None:
            self.missing.append(request_hash)
        return answer

    def regress(self, context: pd.DataFrame, query: pd.DataFrame, features: Any, target: str) -> pd.DataFrame:
        """Same signature as the function the forecasting layers receive."""
        return self.regress_frame(context, query, features, target)
