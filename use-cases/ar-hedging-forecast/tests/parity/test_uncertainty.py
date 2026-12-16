"""Uncertainty of the future cash, bands and totals: same numbers as the research code."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.forecasting.cash_uncertainty import propagate_f_uncertainty
from app.forecasting.config import load_forecast_config
from app.forecasting.layer_b import layer_b_to_invoice_cohorts
from app.forecasting.layer_c import compute_layer_c_cycle
from app.forecasting.model_f import billed_to_cut_eur, combine_cohorts, predict_curve_at_cut
from app.forecasting.uncertainty import calibrate_total_band
from app.forecasting.volume_uncertainty import (
    build_layer_b_line_sd,
    c0_uncertainty_by_org,
    plan_active_keys,
    plan_billing_uncertainty_by_org,
)
from tests.parity import research_cache as rc
from tests.parity import test_layer_c as layer_c_parity

CURRENCIES = ("EUR", "CHF", "DKK", "GBP", "NOK", "SEK", "USD")


def _cases() -> list:
    """(cycle, variant) with stored deviations."""
    if not rc.available() or rc.master_data_dir() is None:
        return []
    return [tuple(Path(f).stem.split("_", 3)[2:]) for v in ("C0", "PLAN_ORG") for f in sorted(rc.MULTI.glob(f"cash_sd_20??-??_{v}.csv"))]


@pytest.mark.parametrize(("cycle", "variant"), _cases())
def test_cash_deviation_matches_research(cycle, variant):
    """Deviation from payment shares, layer B volume and layer C volume, per currency and month."""
    expected = pd.read_csv(rc.MULTI / f"cash_sd_{cycle}_{variant}.csv")
    cut, month, cfg = rc.cutoff_map()[pd.Period(cycle, "M")], pd.Period(cycle, "M"), load_forecast_config()
    h_max = int(expected["H"].max())
    inputs = layer_c_parity._inputs()
    billing = inputs["cycle_billing"]
    horizons = [k for k in range(h_max + 1)]
    layer_c = compute_layer_c_cycle(
        variant=variant, cycle_month=cycle, cutoff=cut, horizons=horizons, plan_version=cfg.demand_plan_version,
        alpha_weight=cfg.layer_c_alpha_weight, default_w=cfg.layer_c_alpha_weight_default, window_cycles=cfg.layer_c_window_cycles, **inputs,
    )
    b = layer_b_to_invoice_cohorts(inputs["b_preds"], inputs["payer_weights"])
    b = b[(b["ORIGIN"] == cut) & (pd.PeriodIndex(b["ISSUE_MONTH"].astype(str), freq="M") <= month + h_max)]
    cohorts, payer_map = combine_cohorts(b, layer_c.c_rows, cut, billed_to_cut_eur(rc.roots(), cut), cfg.cohort_min_payer_eur)
    client = rc.ReplayClient()
    curve = predict_curve_at_cut(
        rc.roots(), rc.events(), cohorts, cut, knb1=rc.customer_terms(), t052=rc.payment_terms(), config=cfg, rpt_regress_fn=client.regress
    )
    plan_sd = plan_billing_uncertainty_by_org(layer_c.c_org, layer_c.plan_vs_real, layer_c.alpha, layer_c.weight_info)
    b_sd = build_layer_b_line_sd(inputs["b_preds"], inputs["payer_weights"], inputs["open_items"], cut, plan_active_keys(plan_sd), payer_map)
    got = propagate_f_uncertainty(
        cohorts, curve, cut_cycle=cycle, target_months=[month + h for h in range(1, h_max + 1)], b_line_sd=b_sd, c_rows=layer_c.c_rows,
        b_org=layer_c.b_org, c0_sd=c0_uncertainty_by_org(billing, cycle, cut, horizons=horizons), plan_sd=plan_sd, currencies=CURRENCIES,
    )
    both = expected.merge(got, on=["TARGET_MONTH", "H", "CCY"], how="outer", suffixes=("_REF", ""), indicator=True)
    assert (both["_merge"] == "both").all()
    for part in ("RATE", "VOL_B", "VOL_C", "TOT"):
        for unit in ("DC", "EUR"):
            col = f"F_{part}_SD_{unit}"
            np.testing.assert_allclose(both[col], both[f"{col}_REF"], rtol=1e-9, atol=1e-6, err_msg=col)


@lru_cache(maxsize=1)
def _bands() -> pd.DataFrame:
    """Stored bands of the published forecast (sales plan, unlinked receipts, Student t)."""
    b = pd.read_csv(rc.MULTI / "cash_bands_panel.csv", dtype={"ORIGIN_CYCLE": str})
    return b[(b["VARIANT"] == "PLAN_ORG_U") & (b["BAND_METHOD"] == "rms_student_t")].reset_index(drop=True)


def _recovered() -> pd.DataFrame:
    """Bands with the deviation recovered from what the application stores (two decimals, no number of past errors)."""
    from app.forecasting.uncertainty import invert_ind_sd

    b = _bands().copy()
    b["IND_SD_BACK"] = [
        invert_ind_sd(round(r.HALF_WIDTH_80, 2), r.K_FACTOR, "rms_student_t", p33=round(r.P33, 2), p50=round(r.P50, 2), p90=round(r.P90, 2),
                      recount=r.N_PAST_OBS)
        for r in b.itertuples(index=False)
    ]
    return b


def test_stored_ranges_give_back_their_deviation():
    """Every stored range gives back its standard deviation (0.01 %)."""
    b = _recovered()
    np.testing.assert_allclose(b["IND_SD_BACK"].astype(float), b["IND_SD_EFF"], rtol=1e-4)


@pytest.mark.parametrize("cycle", rc.PLAN_CYCLES)
def test_ranges_match_research_with_recovered_past_errors(cycle):
    """Factor k and P10-P90 of every cycle, calibrated on past errors with recovered deviations."""
    b = _recovered()
    past = b[b["ORIGIN_CYCLE"] < cycle].assign(IND_SD=lambda d: d["IND_SD_BACK"].astype(float))
    current = b[b["ORIGIN_CYCLE"] == cycle].reset_index(drop=True)
    got = calibrate_total_band(current[["ORIGIN_CYCLE", "TARGET_MONTH", "H", "SEGMENT", "FORECAST", "IND_SD"]], past, cycle, method="rms_student_t")
    np.testing.assert_allclose(got["K_FACTOR"], current["K_FACTOR"], rtol=2e-4)
    for col in ("P10", "P33", "P90"):
        np.testing.assert_allclose(got[col], current[col], rtol=2e-4, atol=1.0, err_msg=col)
    assert (got["N_PAST_OBS"] == current["N_PAST_OBS"]).all()
