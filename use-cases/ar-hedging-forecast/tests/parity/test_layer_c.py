"""Layer C (future invoices from the sales plan): same factors, weight and amounts as the research code."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from app.forecasting.config import load_forecast_config
from app.forecasting.layer_c import LayerCResult, compute_layer_c_cycle
from tests.parity import research_cache as rc

LAYER_C = rc.CACHE / "layer_c"


@lru_cache(maxsize=1)
def _inputs() -> dict:
    """Research inputs of layer C with the column names ``api/`` uses."""
    orgs = pd.read_parquet(LAYER_C / "invoice_orgs.parquet")[["ROOT_INVOICE_KEY", "SALES_ORG"]]
    items = pd.read_parquet(rc.MULTI / "open_items_eval.parquet")
    order_orgs = pd.read_parquet(LAYER_C / "order_orgs.parquet")
    plan = pd.read_parquet(LAYER_C / "demand_plan.parquet").rename(columns={"PLAN_VALUE_LC": "PLAN_EUR"})
    return {
        "cycle_billing": pd.read_parquet(rc.MULTI / "cycle_billing_k4.parquet"),
        "demand_plan": plan,
        "invoices": rc.roots().merge(orgs, on="ROOT_INVOICE_KEY", how="left"),
        "events": rc.events(),
        "b_preds": pd.read_parquet(rc.MULTI / "preds_B_K4.parquet"),
        "payer_weights": pd.read_parquet(rc.MULTI / "payer_weights_eval.parquet"),
        "open_items": items.merge(order_orgs.rename(columns={"SALES_ORG": "VKORG"}), on="VBELN", how="left"),
    }


@lru_cache(maxsize=None)
def _expected_rows(cycle: str) -> pd.DataFrame:
    """Stored layer C rows of a cycle (variant PLAN_ORG)."""
    rows = pd.read_parquet(rc.MULTI / f"c_rows_{cycle}.parquet")
    return rows[rows["VARIANT"] == "PLAN_ORG"]


@lru_cache(maxsize=None)
def _result(cycle: str) -> LayerCResult:
    """Layer C of a cycle computed by ``api/`` on the research inputs."""
    cfg = load_forecast_config()
    return compute_layer_c_cycle(
        variant="PLAN_ORG", cycle_month=cycle, cutoff=rc.cutoff_map()[pd.Period(cycle, "M")],
        horizons=sorted(_expected_rows(cycle)["HORIZON_K"].unique()), plan_version=cfg.demand_plan_version,
        alpha_weight=cfg.layer_c_alpha_weight, default_w=cfg.layer_c_alpha_weight_default,
        window_cycles=cfg.layer_c_window_cycles, **_inputs(),
    )


@pytest.mark.parametrize("cycle", rc.PLAN_CYCLES)
def test_weight_w(cycle):
    """Weight w and plan freshness of every published cycle."""
    expected = pd.read_csv(LAYER_C / "w_by_cut.csv", dtype={"CYCLE": str}).set_index("CYCLE").loc[cycle]
    got = _result(cycle)
    assert got.weight_w == pytest.approx(expected["W_AUTO"], abs=1e-6)
    assert got.weight_info["W_SOURCE"] == expected["W_SOURCE"]
    assert got.plan_role == expected["ROLE"]


@pytest.mark.parametrize("cycle", rc.PLAN_CYCLES)
def test_amount_per_sales_organisation(cycle):
    """Plan, factor and layer C per sales organisation and month."""
    expected = pd.read_csv(rc.MULTI / f"org_detail_{cycle}.csv").query("VARIANT == 'PLAN_ORG'")
    got = _result(cycle).c_org
    both = expected.merge(got, on=["SALES_ORG", "HORIZON_K"], how="outer", suffixes=("_REF", ""), indicator=True)
    assert (both["_merge"] == "both").all()
    for col in ("PLAN_EUR", "ALPHA", "EXPECTED_EUR", "B_EUR", "RAW_C_EUR", "C_EUR"):
        np.testing.assert_allclose(both[col], both[f"{col}_REF"], rtol=1e-9, atol=1e-6, err_msg=col)
    assert (both["ALPHA_SOURCE"] == both["ALPHA_SOURCE_REF"]).all()
    assert (both["SNAPSHOT_AGE_DAYS"] == both["SNAPSHOT_AGE_DAYS_REF"]).all()


@pytest.mark.parametrize("cycle", rc.PLAN_CYCLES)
def test_rows(cycle):
    """Every invoice row (organisation, payer, currency, month)."""
    key = ["SALES_ORG", "PAYER", "WAERS", "HORIZON_K", "ISSUE_MONTH", "SOURCE"]
    expected = _expected_rows(cycle).copy()
    expected["ISSUE_MONTH"] = expected["ISSUE_MONTH"].astype(str)
    both = expected.merge(_result(cycle).c_rows, on=key, how="outer", suffixes=("_REF", ""), indicator=True)
    assert (both["_merge"] == "both").all(), both[both["_merge"] != "both"].head()
    for col in ("AMOUNT_DC", "AMOUNT_EUR"):
        np.testing.assert_allclose(both[col], both[f"{col}_REF"], rtol=1e-9, atol=1e-6, err_msg=col)
