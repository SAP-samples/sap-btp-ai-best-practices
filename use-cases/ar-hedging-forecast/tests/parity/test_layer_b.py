"""Layer B (invoices from open orders): same requests and same predictions as the research code."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from app.forecasting.config import load_forecast_config
from app.forecasting.layer_b import layer_b_to_invoice_cohorts, predict_layer_b_cycle
from tests.parity import research_cache as rc


@lru_cache(maxsize=1)
def _panel() -> pd.DataFrame:
    """Stored research panel with typed columns."""
    df = pd.read_parquet(rc.MULTI / "panel_fbl5n_k4.parquet")
    df["TARGET_MONTH"] = pd.PeriodIndex(df["TARGET_MONTH"].astype(str).str[:7], freq="M")
    return df


@lru_cache(maxsize=1)
def _expected() -> pd.DataFrame:
    """Stored research predictions."""
    df = pd.read_parquet(rc.MULTI / "preds_B_K4.parquet")
    df["ORIGIN"] = pd.to_datetime(df["ORIGIN"])
    return df


def _cycles() -> list:
    """Cycles with stored predictions."""
    if not rc.available():
        return []
    origins = set(_expected()["ORIGIN"])
    return sorted(str(m) for m, ts in rc.cutoff_map().items() if ts in origins)


@pytest.mark.parametrize("cycle", _cycles())
def test_layer_b_matches_research(cycle):
    """Features, requests, shares and deviations from the stored panel."""
    cut = rc.cutoff_map()[pd.Period(cycle, "M")]
    expected = _expected()[_expected()["ORIGIN"] == cut]
    client = rc.ReplayClient()
    got = predict_layer_b_cycle(
        _panel(), cut, horizons=sorted(expected["HORIZON_K"].unique()), config=load_forecast_config(), rpt_regress_fn=client.regress
    )
    assert client.missing == []
    both = expected.merge(got, on=["ORIGIN", "LINE", "WAERK", "STATUS", "HORIZON_K"], how="outer", suffixes=("_REF", ""), indicator=True)
    assert (both["_merge"] == "both").all()
    for col in ("PRED_SHARE", "LOW_SHARE", "HIGH_SHARE", "POOL_RATE", "PRED_DC", "PRED_EUR", "IND_SD_DC", "IND_SD_EUR"):
        np.testing.assert_allclose(both[col], both[f"{col}_REF"], rtol=1e-9, atol=1e-6, err_msg=col)


def test_invoice_cohorts_keep_the_total():
    """Splitting the lines by payer does not change the amount per month and currency."""
    weights = pd.read_parquet(rc.MULTI / "payer_weights_eval.parquet")
    preds = _expected()
    cohorts = layer_b_to_invoice_cohorts(preds, weights)
    by_line = preds.groupby(["ORIGIN", "WAERK", "ISSUE_MONTH"])["PRED_EUR"].sum()
    by_payer = cohorts.groupby(["ORIGIN", "WAERS", "ISSUE_MONTH"])["AMOUNT_EUR"].sum()
    np.testing.assert_allclose(by_line.to_numpy(), by_payer.to_numpy(), rtol=1e-9)


orders_built = pytest.mark.skipif(not (rc.PARITY_INPUTS / "open_items.parquet").exists(), reason="run tests/parity/build_order_inputs.py first")


@lru_cache(maxsize=1)
def _built() -> tuple:
    """Panel, payer shares, open items and cycle billing built by ``api/`` from the rebuilt orders."""
    from app.forecasting.layer_b_panel import build_snapshot_panel_and_billing

    orgs = pd.read_parquet(rc.CACHE / "layer_c" / "invoice_orgs.parquet")[["ROOT_INVOICE_KEY", "SALES_ORG"]]
    cfg = load_forecast_config()
    return build_snapshot_panel_and_billing(
        pd.read_parquet(rc.PARITY_INPUTS / "open_items.parquet"),
        rc.roots().merge(orgs, on="ROOT_INVOICE_KEY", how="left"),
        pd.read_parquet(rc.PARITY_INPUTS / "links.parquet"),
        rc.events(), rc.cutoff_map(), horizons=cfg.billing_horizons_cut, min_payer_eur=cfg.layer_b_min_payer_eur,
        as_of_lag_days=cfg.as_of_lag_days,
    )


@orders_built
def test_panel_matches_research():
    """Every line of every cut-off: features, invoiced amounts, knowledge date and rate.

    The values differ in the last digit of a double (the items are added up in another order), so the
    hashes of these requests are not compared; ``test_layer_b_matches_research`` compares the hashes
    of the requests built from the stored panel.
    """
    keys = ["ORIGIN", "LINE", "WAERK", "STATUS", "HORIZON_K"]
    both = _panel().merge(_built()[0], on=keys, how="outer", suffixes=("_REF", ""), indicator=True)
    assert (both["_merge"] == "both").all(), both["_merge"].value_counts().to_dict()
    for col in ("OPEN_DC", "OPEN_EUR", "N_ITEMS", "LOG_OPEN_EUR", "LOG_AVG_ITEM_EUR", "DAYS_SINCE_ERDAT_W", "DAYS_TO_EDATU_W",
                "EDATU_DAY_W", "DELIVERED_SHARE", "CONFIRMED_SHARE", "BILLED_DC", "BILLED_EUR", "RATE"):
        np.testing.assert_allclose(both[col], both[f"{col}_REF"], rtol=1e-9, atol=1e-4, err_msg=col)
    for col in ("CUSTOMER_ID", "AUART_MAIN", "VKORG_MAIN", "ZTERM_MAIN"):
        assert (both[col].fillna("") == both[f"{col}_REF"].fillna("")).all(), col
    assert (both["KNOWN_DATE_MAX"].fillna(pd.Timestamp(0)) == both["KNOWN_DATE_MAX_REF"].fillna(pd.Timestamp(0))).all()


@orders_built
def test_cycle_billing_matches_research():
    """Later invoices of every cut-off, in and out of layer B, are the research ones."""
    keys = ["ORIGIN", "CYCLE_MONTH", "HORIZON_K", "TARGET_MONTH", "SALES_ORG", "PAYER", "WAERS", "IN_B"]
    cols = ["AMOUNT_DC", "AMOUNT_EUR", "GROSS_DC", "GROSS_EUR"]
    ref = pd.read_parquet(rc.MULTI / "cycle_billing_k4.parquet").groupby(keys)[cols].sum()
    got = _built()[3].groupby(keys)[cols].sum()
    both = ref.join(got, how="outer", suffixes=("_REF", ""))
    for col in cols:
        np.testing.assert_allclose(both[col].fillna(0.0), both[f"{col}_REF"].fillna(0.0), rtol=1e-9, atol=1e-4, err_msg=col)
