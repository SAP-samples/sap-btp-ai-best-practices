"""Configuration for the SAP BDC reference ETL (raw ERP extracts -> ``ARCF_DP_*``).

All customer-specific parameters (company code, order types, automatic cash-application
user IDs, demand-plan providers, and key prefixes) are passed via CLI flags or environment
variables rather than hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class EtlConfig:
    """Runtime configuration for ``bdc_etl_reference/build_data_products.py``."""

    company_code: str
    period_start: str = "2024-10-01"
    local_ccy: str = "EUR"
    as_of_lag_days: int = 5
    cutoff_mode: str = "cut"  # "cut" (FBL5N download cut-off) or "eom" (month-end)
    chain_max_hops: int = 5
    residual_posting_keys: Tuple[str, ...] = ("06", "04")
    payment_document_types: Tuple[str, ...] = ("DZ",)
    payment_posting_keys: Tuple[str, ...] = ("15",)
    auto_clearing_users: Tuple[str, ...] = ()
    order_types: Tuple[str, ...] = ()
    demand_plan_providers: Tuple[str, ...] = ()
    demand_plan_key_prefix: str = ""
    demand_plan_version: str = ""
    base_rate_type: str = "M"
    fx_start: str = "2024-01"
    control_cash_tolerance: float = 0.02
    control_cash_min_gap: float = 50_000.0
    control_unchained_residual_max_share: float = 0.01
    control_nonbank_cash_max_share: float = 0.15
    insert_chunk_rows: int = 5000
    strict: bool = True
    progress: bool = True
