"""Frozen forecasting hyperparameters loaded from ``frozen_params.json`` with env overrides."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

FROZEN_PARAMS_PATH = Path(__file__).resolve().parent / "frozen_params.json"


@dataclass(frozen=True)
class ForecastConfig:
    """Immutable hyperparameter configuration for the multi-horizon A + F(B + C) + U pipeline."""

    model_name: str = "sap-rpt-1.6"
    model_version: str = "1"
    seeds: Tuple[int, ...] = (20261122, 1, 2, 3, 4)
    draw_rows: int = 500
    batch_rows: int = 512
    cash_horizons: Tuple[int, ...] = (1, 2, 3, 4)
    billing_horizons_cut: Tuple[int, ...] = (0, 1, 2, 3, 4)
    # First past cut-off the models may learn from (None = every cut-off of the calendar). Earlier
    # cut-offs only hold part of the open invoices, because the invoice history starts with the extract.
    first_cut_month: Optional[str] = None
    # Days after month end in which an invoice entered in SAP still belongs to that month.
    as_of_lag_days: int = 5

    # Layer A (open invoices)
    layer_a_n_ctx: int = 6
    layer_a_min_cust_eur: float = 100_000.0
    layer_a_min_ctx_line_eur: float = 50_000.0

    # Layer B (open sales orders)
    layer_b_min_payer_eur: float = 100_000.0
    layer_b_min_ccy_status_eur: float = 50_000.0
    layer_b_ctx_months: int = 12

    # Layer C (sales / demand plan)
    demand_plan_version: str = "900"
    layer_c_alpha_weight: str = "auto"
    layer_c_alpha_weight_default: float = 3.0
    layer_c_window_cycles: int = 3

    # Model F (invoice-to-cash conversion curves)
    cohort_min_payer_eur: float = 100_000.0
    model_f_ctx_months: int = 12
    model_f_max_lag: int = 5
    cut_curve_horizon_months: int = 5

    # Unlinked bank receipts U
    unlinked_window_months: int = 12

    # Runtime execution controls
    use_rpt_cache: bool = True
    rpt_offline: bool = False


def load_forecast_config(
    *,
    use_rpt_cache: bool | None = None,
    rpt_offline: bool | None = None,
) -> ForecastConfig:
    """Load frozen hyperparameters from ``frozen_params.json`` plus safe runtime env overrides."""
    raw = json.loads(FROZEN_PARAMS_PATH.read_text(encoding="utf-8"))
    la = raw.get("layer_a", {})
    lb = raw.get("layer_b", {})
    lc = raw.get("layer_c", {})
    mf = raw.get("model_f", {})
    ul = raw.get("unlinked", {})

    env_cache = os.getenv("RPT_USE_CACHE", "true").strip().lower() not in ("0", "false", "no")
    env_offline = os.getenv("RPT_OFFLINE", "").strip().lower() in ("1", "true", "yes")

    return ForecastConfig(
        model_name=os.getenv("RPT_MODEL_NAME", raw.get("model_name", "sap-rpt-1.6")).strip(),
        model_version=str(raw.get("model_version", "1")),
        seeds=tuple(int(s) for s in raw.get("seeds", [20261122, 1, 2, 3, 4])),
        draw_rows=int(raw.get("draw_rows", 500)),
        batch_rows=int(raw.get("batch_rows", 512)),
        cash_horizons=tuple(int(h) for h in raw.get("cash_horizons", [1, 2, 3, 4])),
        billing_horizons_cut=tuple(int(k) for k in raw.get("billing_horizons_cut", [0, 1, 2, 3, 4])),
        first_cut_month=raw.get("first_cut_month"),
        as_of_lag_days=int(raw.get("as_of_lag_days", 5)),
        layer_a_n_ctx=int(la.get("n_ctx", 6)),
        layer_a_min_cust_eur=float(la.get("min_cust_eur", 100_000.0)),
        layer_a_min_ctx_line_eur=float(la.get("min_ctx_line_eur", 50_000.0)),
        layer_b_min_payer_eur=float(lb.get("min_payer_eur", 100_000.0)),
        layer_b_min_ccy_status_eur=float(lb.get("min_ccy_status_eur", 50_000.0)),
        layer_b_ctx_months=int(lb.get("ctx_months", 12)),
        demand_plan_version=str(lc.get("demand_plan_version", "900")),
        layer_c_alpha_weight=str(lc.get("alpha_weight", "auto")),
        layer_c_alpha_weight_default=float(lc.get("alpha_weight_default", 3.0)),
        layer_c_window_cycles=int(lc.get("window_cycles", 3)),
        cohort_min_payer_eur=float(mf.get("cohort_min_payer_eur", 100_000.0)),
        model_f_ctx_months=int(mf.get("ctx_months", 12)),
        model_f_max_lag=int(mf.get("max_lag", 5)),
        cut_curve_horizon_months=int(mf.get("cut_curve_horizon_months", 5)),
        unlinked_window_months=int(ul.get("window_months", 12)),
        use_rpt_cache=env_cache if use_rpt_cache is None else bool(use_rpt_cache),
        rpt_offline=env_offline if rpt_offline is None else bool(rpt_offline),
    )
