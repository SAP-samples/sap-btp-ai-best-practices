"""Layer A (cash from open invoices): same requests and same result as the research code."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.forecasting.config import load_forecast_config
from app.forecasting.layer_a import predict_layer_a_cycle
from tests.parity import research_cache as rc


def _expected() -> pd.DataFrame:
    """Stored research result: cash per cycle, months ahead and currency."""
    return pd.read_csv(rc.MULTI / "layer_a_h.csv", dtype={"CYCLE": str})


@pytest.mark.parametrize("cycle", sorted(set(_expected()["CYCLE"])) if rc.available() else [])
def test_layer_a_matches_research(cycle):
    """Every request of the cycle is in the research cache and the cash per currency is identical."""
    expected = _expected().query("CYCLE == @cycle")
    horizons = sorted(expected["H"].unique())
    client = rc.ReplayClient()
    cuts = rc.cuts_up_to(cycle)
    got, _ = predict_layer_a_cycle(
        rc.roots(), rc.events(), rc.credits(), cuts, cycle,
        config=load_forecast_config(use_rpt_cache=True), rpt_regress_fn=client.regress, horizons=horizons,
    )
    assert client.missing == []
    both = expected.merge(got, on=["CYCLE", "H", "CCY"], how="outer", suffixes=("_REF", ""), indicator=True)
    assert (both["_merge"] == "both").all(), both[both["_merge"] != "both"]
    for col in ("A_DC", "A_EUR", "A_IND_SD_DC", "A_IND_SD_EUR"):
        np.testing.assert_allclose(both[col], both[f"{col}_REF"], rtol=1e-9, atol=1e-6, err_msg=col)
