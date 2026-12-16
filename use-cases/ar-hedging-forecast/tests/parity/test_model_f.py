"""Model F (cash from future invoices): same requests and same cash as the research code."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.forecasting.config import load_forecast_config
from app.forecasting.layer_b import layer_b_to_invoice_cohorts
from app.forecasting.model_f import billed_to_cut_eur, combine_cohorts, invoices_to_cash, predict_curve_at_cut
from tests.parity import research_cache as rc


def _cases() -> list:
    """(cycle, variant) with stored cash."""
    if not rc.available() or rc.master_data_dir() is None:
        return []
    files = sorted(rc.MULTI.glob("cash_20??-??_C0.csv")) + sorted(rc.MULTI.glob("cash_20??-??_PLAN_ORG.csv"))
    return [tuple(Path(f).stem.split("_", 2)[1:]) for f in files]


@lru_cache(maxsize=1)
def _b_cohorts() -> pd.DataFrame:
    """Invoices of layer B of every stored cycle."""
    preds = pd.read_parquet(rc.MULTI / "preds_B_K4.parquet")
    return layer_b_to_invoice_cohorts(preds, pd.read_parquet(rc.MULTI / "payer_weights_eval.parquet"))


@pytest.mark.parametrize(("cycle", "variant"), _cases())
def test_model_f_matches_research(cycle, variant):
    """Every request of the cycle is in the research cache and the cash per currency is identical."""
    expected = pd.read_csv(rc.MULTI / f"cash_{cycle}_{variant}.csv")
    cut, month = rc.cutoff_map()[pd.Period(cycle, "M")], pd.Period(cycle, "M")
    h_max = int(expected["H"].max())
    cfg = load_forecast_config()
    b = _b_cohorts()
    b = b[(b["ORIGIN"] == cut) & (pd.PeriodIndex(b["ISSUE_MONTH"].astype(str), freq="M") <= month + h_max)]
    c = pd.read_parquet(rc.MULTI / f"c_rows_{cycle}.parquet")
    c = c[(c["VARIANT"] == variant) & (c["HORIZON_K"] <= h_max)]
    cohorts, _ = combine_cohorts(b, c, cut, billed_to_cut_eur(rc.roots(), cut), cfg.cohort_min_payer_eur)
    client = rc.ReplayClient()
    curve = predict_curve_at_cut(
        rc.roots(), rc.events(), cohorts, cut, knb1=rc.customer_terms(), t052=rc.payment_terms(), config=cfg, rpt_regress_fn=client.regress
    )
    assert client.missing == []
    cash = invoices_to_cash(cohorts, curve)
    cash["H"] = [pd.Period(m, "M").ordinal - month.ordinal for m in cash["TARGET_MONTH"]]
    got = cash[cash["H"].between(1, h_max)].groupby(["H", "WAERS", "LAYER"], as_index=False)[["CASH_DC", "CASH_EUR"]].sum()
    got["LAYER"] = got["LAYER"].map({"LAYER_B": "F_B", "LAYER_C": "F_C"})
    both = expected.merge(got.rename(columns={"WAERS": "CCY"}), on=["H", "CCY", "LAYER"], how="outer", suffixes=("_REF", ""), indicator=True)
    assert (both["_merge"] == "both").all()
    for col in ("CASH_DC", "CASH_EUR"):
        np.testing.assert_allclose(both[col], both[f"{col}_REF"], rtol=1e-9, atol=1e-4, err_msg=col)
