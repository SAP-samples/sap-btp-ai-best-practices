"""Unit tests for the ported multi-horizon A + F(B + C) + U forecasting modules.

All fixtures are 100% synthetic DataFrames with a deterministic mocked RPT regressor so the
suite runs offline in milliseconds with zero HANA or AI Core network calls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.db.connection import get_engine, reset_engine
from app.db.schema import ensure_schema, reset_schema_ready
from app.forecasting.config import ForecastConfig, load_forecast_config
from app.forecasting.cutoffs import CutoffPlan
from app.forecasting.cycle import CycleInputs, compute_cycle
from app.forecasting.rpt_client import RPTOfflineMissError, SAPRPTClient
from app.forecasting.uncertainty import calibrate_total_band, compute_variance_shares


def _mock_rpt_regress(context: pd.DataFrame, query: pd.DataFrame, features, target: str) -> pd.DataFrame:
    """Deterministic stand-in for SAP-RPT-1.6 regression returning context mean +- 0.08."""
    mean_val = float(pd.to_numeric(context[target], errors="coerce").mean()) if not context.empty else 0.35
    if not np.isfinite(mean_val):
        mean_val = 0.35
    pred = np.full(len(query), mean_val, dtype=float)
    return pd.DataFrame(
        {
            "PRED": pred,
            "LOW": np.clip(pred - 0.08, 0.0, 1.0),
            "HIGH": np.clip(pred + 0.08, 0.0, 1.0),
        }
    )


def _synthetic_dataset():
    """Create 12 months of synthetic AR invoices, payment events, orders, links, plan, and bank actuals."""
    months = pd.period_range("2025-07", "2026-06", freq="M")
    cutoff_map = {m: pd.Timestamp(f"{m}-25") for m in months}

    inv_rows = []
    ev_rows = []
    link_rows = []
    snap_rows = []
    plan_rows = []
    bank_rows = []

    for idx, m in enumerate(months):
        cut = cutoff_map[m]
        for c_i, (cust, ccy, fx, sorg) in enumerate(
            [
                ("CUST001", "EUR", 1.0, "SO01"),
                ("CUST002", "GBP", 1.16, "SO02"),
                ("CUST003", "EUR", 1.0, "SO01"),  # smaller customer -> SMALL_CUSTOMERS
            ]
        ):
            amt_eur = 180_000.0 if c_i < 2 else 40_000.0
            amt_dc = round(amt_eur / fx, 2)
            # Mid-month invoice (open at cut) and tail invoice (issued day 28 -> k=0)
            for suffix, day in (("A", 12), ("T", 28)):
                inv_key = f"DEMO-{m}-{cust}-{suffix}"
                post_dt = pd.Timestamp(f"{m}-{day:02d}")
                due_dt = post_dt + pd.Timedelta(days=30)
                inv_rows.append(
                    {
                        "ITEM_KEY": inv_key,
                        "ROOT_INVOICE_KEY": inv_key,
                        "BUKRS": "DEMO",
                        "KUNNR": cust,
                        "WAERS": ccy,
                        "BUDAT": post_dt,
                        "CPUDT": post_dt,
                        "BLDAT": post_dt,
                        "AUGDT": due_dt + pd.Timedelta(days=3),
                        "NET_DUE_DATE": due_dt,
                        "ZTERM": "Z030",
                        "WRBTR": amt_dc,
                        "DMBTR": amt_eur,
                        "ITEM_ROLE": "ROOT",
                        "IS_REVERSED": False,
                        "IN_WINDOW": True,
                        "SALES_ORG": sorg,
                    }
                )
                # Pay in month m+1 (for mid-month) or m+2 (for tail)
                pay_dt = pd.Timestamp(f"{m + (1 if suffix == 'A' else 2)}-15")
                if pay_dt <= pd.Timestamp("2026-06-25"):
                    ev_rows.append(
                        {
                            "ROOT_INVOICE_KEY": inv_key,
                            "EVENT_TYPE": "FULL",
                            "LABEL_SOURCE": "DIRECT",
                            "EVENT_DATE": pay_dt,
                            "KNOWN_DATE": pay_dt + pd.Timedelta(days=1),
                            "PAID_AMOUNT_DC": amt_dc * 0.92,
                            "PAID_AMOUNT_LC": amt_eur * 0.92,
                        }
                    )
                if suffix == "A":
                    # Link mid-month invoice to order open at previous cut
                    ord_id = f"ORD-{m - 1}-{cust}"
                    link_rows.append(
                        {
                            "ROOT_INVOICE_KEY": inv_key,
                            "VBELN": ord_id,
                            "POSNR": "000010",
                            "ALLOC_SHARE": 1.0,
                        }
                    )

            # Open order snapshot at cut
            snap_rows.append(
                {
                    "ORIGIN": cut,
                    "VBELN": f"ORD-{m}-{cust}",
                    "POSNR": "000010",
                    "PAYER": cust,
                    "WAERK": ccy,
                    "VKORG": sorg,
                    "AUART": "STD",
                    "ZTERM": "Z030",
                    "STATUS": "EDATU_H1",
                    "OPEN_DC": amt_dc,
                    "OPEN_EUR": amt_eur,
                    "ERDAT": cut - pd.Timedelta(days=10),
                    "EDATU_T0": cut + pd.Timedelta(days=20),
                    "IS_DELIVERED": False,
                    "IS_CONFIRMED": True,
                    "DELIVERED_SHARE": 0.0,
                    "CONFIRMED_SHARE": 1.0,
                }
            )

        # Demand plan snapshot published on the 10th of each month covering m..m+4
        snap_dt = pd.Timestamp(f"{m}-10")
        for k in range(0, 5):
            for sorg, plan_eur in (("SO01", 450_000.0), ("SO02", 400_000.0)):
                plan_rows.append(
                    {
                        "SNAPSHOT_DATE": snap_dt,
                        "PLAN_VERSION": "900",
                        "SALES_ORG": sorg,
                        "TARGET_MONTH": str(m + k),
                        "PLAN_EUR": plan_eur,
                        "CURRENCY": "EUR",
                    }
                )

        # Monthly bank actuals (slightly above linked cash to produce positive U)
        for ccy, bank_dc in (("EUR", 430_000.0), ("GBP", 315_000.0)):
            bank_rows.append(
                {
                    "VALUE_MONTH": str(m),
                    "CURRENCY": ccy,
                    "ACTUAL_BANK_DC": bank_dc,
                    "LINE_COUNT": 12,
                }
            )

    t052 = pd.DataFrame([{"ZTERM": "Z030", "ZTAG1": "30", "ZTAG2": "0", "ZTAG3": "0"}])
    knb1 = pd.DataFrame([{"KUNNR": "CUST001", "ZTERM": "Z030"}, {"KUNNR": "CUST002", "ZTERM": "Z030"}])
    credits = pd.DataFrame(columns=["ROOT_INVOICE_KEY", "KNOWN_DATE", "CREDIT_AMOUNT_DC", "CREDIT_AMOUNT_LC"])
    return (
        pd.DataFrame(inv_rows),
        pd.DataFrame(ev_rows),
        credits,
        pd.DataFrame(snap_rows),
        pd.DataFrame(link_rows),
        pd.DataFrame(plan_rows),
        pd.DataFrame(bank_rows),
        knb1,
        t052,
        cutoff_map,
    )


def test_frozen_config_loads_defaults():
    cfg = load_forecast_config()
    assert cfg.model_name == "sap-rpt-1.6"
    assert len(cfg.seeds) == 5
    assert cfg.cash_horizons == (1, 2, 3, 4)
    assert cfg.layer_a_min_cust_eur == 100_000.0


def _compute(origin="2026-06", variant="PLAN_ORG", with_unlinked=True):
    """Forecast of a synthetic cycle with a stand-in for SAP-RPT-1."""
    roots, events, credits, snaps, links, plan, bank, knb1, t052, cutoff_map = _synthetic_dataset()
    bank = bank.rename(columns={"VALUE_MONTH": "value_month", "CURRENCY": "currency", "ACTUAL_BANK_DC": "actual_febep_dc"})
    cuts = {m: ts for m, ts in cutoff_map.items() if m <= pd.Period(origin, "M")}
    cutoffs = CutoffPlan(cuts, cuts[pd.Period(origin, "M")], "2026-06-26", 4)
    return compute_cycle(
        CycleInputs(roots, events, credits, snaps, links, plan, bank, knb1, t052), cutoffs, origin_cycle=origin, variant=variant,
        config=ForecastConfig(seeds=(1, 2)), rpt_regress_fn=_mock_rpt_regress, fx_rate={"EUR": 1.0, "GBP": 1.16}.get,
        currencies=("EUR", "GBP"), hedged=("GBP",), with_unlinked=with_unlinked,
    )


def test_compute_cycle_end_to_end():
    """Layers A, B, C, F and U, their deviations and the totals of one synthetic cycle."""
    res = _compute()
    assert set(res.lines["CCY"]) == {"EUR", "GBP"} and len(res.lines) == 8
    assert (res.lines["A_DC"] >= 0).all() and len(res.drilldown) >= 2
    np.testing.assert_allclose(res.lines["TOTAL_DC"], res.lines[["A_DC", "B_DC", "C_DC", "U_DC"]].sum(axis=1), atol=0.02)
    assert (res.b_preds.groupby(["ORIGIN", "LINE", "WAERK", "STATUS"])["PRED_SHARE"].sum() <= 1.0 + 1e-9).all()
    assert res.layer_c.plan_role == "HEADLINE" and res.layer_c.plan_snapshot_date == "2026-06-10" and res.layer_c.org_detail
    assert {"TAIL", "FULL"} <= set(res.curve["CURVE"])
    assert (res.lines["IND_SD"] > 0).all()
    assert set(res.segments["SEGMENT"]) == {"TOTAL_FX_EUR", "ALL_INCL_EUR"}
    h1 = res.segments[res.segments["H"] == 1].set_index("SEGMENT")
    eur = res.lines[res.lines["H"] == 1]
    assert h1.loc["ALL_INCL_EUR", "FORECAST"] == pytest.approx(eur["TOTAL_EUR"].sum(), abs=0.02)
    # The total deviation is smaller than the sum of the currencies, because they do not miss together.
    assert h1.loc["ALL_INCL_EUR", "IND_SD"] < (eur["IND_SD"] * eur["FX"]).sum()


def test_compute_cycle_without_plan_and_without_unlinked():
    """Variant C0 has no plan detail, and without U the unlinked receipts are 0."""
    res = _compute(variant="C0", with_unlinked=False)
    assert res.layer_c.org_detail == [] and (res.lines["U_DC"] == 0).all() and (res.lines["SD_U"] == 0).all()
    assert set(res.layer_c.c_rows["SOURCE"]) == {"C0"}


def test_variance_shares_and_calibration():
    """Shares add up to 1 and the calibration ignores months that are still open."""
    shares = compute_variance_shares(10.0, 8.0, 5.0, 4.0, 3.0)
    assert pytest.approx(sum(shares.values()), abs=1e-3) == 1.0

    fc_df = pd.DataFrame(
        [
            {"ORIGIN_CYCLE": "2026-06", "TARGET_MONTH": "2026-07", "H": 1, "SEGMENT": "EUR", "FORECAST": 500_000.0, "IND_SD": 45_000.0},
            {"ORIGIN_CYCLE": "2026-06", "TARGET_MONTH": "2026-07", "H": 1, "SEGMENT": "GBP", "FORECAST": 300_000.0, "IND_SD": 30_000.0},
        ]
    )
    past_df = pd.DataFrame(
        [
            {"ORIGIN_CYCLE": "2026-01", "TARGET_MONTH": "2026-02", "H": 1, "SEGMENT": "EUR", "FORECAST": 480_000.0, "ACTUAL": 505_000.0, "IND_SD": 40_000.0},
            {"ORIGIN_CYCLE": "2026-02", "TARGET_MONTH": "2026-03", "H": 1, "SEGMENT": "EUR", "FORECAST": 490_000.0, "ACTUAL": 470_000.0, "IND_SD": 42_000.0},
            {"ORIGIN_CYCLE": "2026-03", "TARGET_MONTH": "2026-04", "H": 1, "SEGMENT": "EUR", "FORECAST": 510_000.0, "ACTUAL": 525_000.0, "IND_SD": 44_000.0},
            {"ORIGIN_CYCLE": "2026-04", "TARGET_MONTH": "2026-05", "H": 1, "SEGMENT": "EUR", "FORECAST": 500_000.0, "ACTUAL": 485_000.0, "IND_SD": 41_000.0},
            # Future target month relative to 2026-06 (must be ignored by anti-leakage filter)
            {"ORIGIN_CYCLE": "2026-05", "TARGET_MONTH": "2026-06", "H": 1, "SEGMENT": "EUR", "FORECAST": 500_000.0, "ACTUAL": 9_999_999.0, "IND_SD": 41_000.0},
        ]
    )
    for method in ("rms_student_t", "rms_normal", "conformal_abs_z"):
        cal = calibrate_total_band(fc_df, past_df, cut_cycle="2026-06", method=method)
        eur_row = cal[cal["SEGMENT"] == "EUR"].iloc[0]
        assert eur_row["N_PAST_EXACT"] == 4
        assert eur_row["K_SOURCE"] == "EXACT"
        assert eur_row["P10"] <= eur_row["P33"] <= eur_row["P50"] <= eur_row["P90"]


def test_rpt_client_hana_cache_and_offline_mode(tmp_path, monkeypatch):
    db_file = tmp_path / "rpt_cache_test.db"
    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("APP_ENV", "development")
    reset_engine()
    reset_schema_ready()

    try:
        with get_engine().begin() as conn:
            ensure_schema(conn)

        call_count = {"n": 0}
        client = SAPRPTClient(model_name="sap-rpt-1.6", use_cache=True, offline=False)

        def _fake_post(payload, *, compress=True, retries=3):
            call_count["n"] += 1
            return {
                "status": {"code": 0},
                "predictions": [
                    {"row_id": "q0-0", "RATE": [{"prediction": 0.42, "confidence_interval": [0.30, 0.54]}]}
                ],
            }

        monkeypatch.setattr(client, "_post_predict_json", _fake_post)
        ctx = pd.DataFrame([{"F1": 1.0, "RATE": 0.4}])
        qry = pd.DataFrame([{"F1": 1.5}])

        r1 = client.regress_frame(ctx, qry, ["F1"], "RATE")
        assert call_count["n"] == 1
        assert pytest.approx(r1["PRED"].iloc[0]) == 0.42
        assert pytest.approx(r1["LOW"].iloc[0]) == 0.30
        assert pytest.approx(r1["HIGH"].iloc[0]) == 0.54

        # Second identical call hits ARCF_RPT_CACHE (zero live calls)
        r2 = client.regress_frame(ctx, qry, ["F1"], "RATE")
        assert call_count["n"] == 1
        assert client.stats["cached"] == 1
        assert pytest.approx(r2["PRED"].iloc[0]) == 0.42

        # Offline client succeeds on cached request, raises RPTOfflineMissError on uncached request
        offline_client = SAPRPTClient(model_name="sap-rpt-1.6", use_cache=True, offline=True)
        r3 = offline_client.regress_frame(ctx, qry, ["F1"], "RATE")
        assert pytest.approx(r3["PRED"].iloc[0]) == 0.42

        with pytest.raises(RPTOfflineMissError):
            offline_client.regress_frame(ctx, pd.DataFrame([{"F1": 99.0}]), ["F1"], "RATE")
    finally:
        reset_engine()
        reset_schema_ready()


def test_run_forecast_cycle_end_to_end_and_missing_dp_guard(tmp_path, monkeypatch):
    from sqlalchemy import text

    from app.forecasting.engine import run_forecast_cycle

    db_file = tmp_path / "full_cycle_test.db"
    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("APP_ENV", "development")
    reset_engine()
    reset_schema_ready()

    try:
        with get_engine().begin() as conn:
            ensure_schema(conn)

        # 1. Fails loudly when ARCF_DP_INVOICE is empty (never copies prior cycles silently)
        with pytest.raises(RuntimeError, match="ARCF_DP_INVOICE"):
            run_forecast_cycle(origin_cycle="2026-06", company_code="DEMO")

        # 2. Populate canonical ARCF_DP_* tables + FX rates from synthetic dataset
        roots, events, _credits, snaps, links, plan, bank, knb1, t052, cutoff_map = _synthetic_dataset()
        with get_engine().begin() as conn:
            for r in roots.itertuples(index=False):
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_DP_INVOICE" (
                            "ITEM_KEY", "ROOT_INVOICE_KEY", "COMPANY_CODE", "CUSTOMER_ID",
                            "CURRENCY", "POSTING_DATE", "ENTRY_DATE", "DOCUMENT_DATE",
                            "CLEARING_DATE", "NET_DUE_DATE", "PAYMENT_TERMS",
                            "AMOUNT_DC", "AMOUNT_LC", "ITEM_ROLE", "IS_REVERSED", "IN_WINDOW",
                            "SALES_ORG"
                        ) VALUES (
                            :ik, :rk, 'DEMO', :cust, :ccy, :bd, :cd, :dd, :ad, :nd, :zt,
                            :adc, :alc, 'ROOT', 0, 1, :sorg
                        )
                        """
                    ),
                    {
                        "ik": r.ITEM_KEY,
                        "rk": r.ROOT_INVOICE_KEY,
                        "cust": r.KUNNR,
                        "ccy": r.WAERS,
                        "bd": r.BUDAT.strftime("%Y-%m-%d"),
                        "cd": r.CPUDT.strftime("%Y-%m-%d"),
                        "dd": r.BLDAT.strftime("%Y-%m-%d"),
                        "ad": r.AUGDT.strftime("%Y-%m-%d"),
                        "nd": r.NET_DUE_DATE.strftime("%Y-%m-%d"),
                        "zt": r.ZTERM,
                        "adc": float(r.WRBTR),
                        "alc": float(r.DMBTR),
                        "sorg": r.SALES_ORG,
                    },
                )
            for idx, r in enumerate(events.itertuples(index=False)):
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_DP_PAYMENT_EVENT" (
                            "EVENT_ID", "COMPANY_CODE", "ROOT_INVOICE_KEY", "EVENT_TYPE",
                            "LABEL_SOURCE", "EVENT_DATE", "KNOWN_DATE",
                            "PAID_AMOUNT_DC", "PAID_AMOUNT_LC"
                        ) VALUES (:eid, 'DEMO', :rk, :et, :ls, :ed, :kd, :pdc, :plc)
                        """
                    ),
                    {
                        "eid": f"ev-{idx}",
                        "rk": r.ROOT_INVOICE_KEY,
                        "et": r.EVENT_TYPE,
                        "ls": r.LABEL_SOURCE,
                        "ed": r.EVENT_DATE.strftime("%Y-%m-%d"),
                        "kd": r.KNOWN_DATE.strftime("%Y-%m-%d"),
                        "pdc": float(r.PAID_AMOUNT_DC),
                        "plc": float(r.PAID_AMOUNT_LC),
                    },
                )
            for idx, r in enumerate(snaps.itertuples(index=False)):
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_DP_OPEN_ORDER_SNAPSHOT" (
                            "SNAPSHOT_ID", "COMPANY_CODE", "SNAPSHOT_DATE", "ORDER_ID", "ITEM_NO",
                            "PAYER_ID", "CURRENCY", "SALES_ORG", "ORDER_TYPE", "PAYMENT_TERMS",
                            "STATUS", "OPEN_DC", "OPEN_LC", "ORDER_DATE", "REQ_DELIVERY_DATE",
                            "IS_DELIVERED", "IS_CONFIRMED", "DELIVERED_SHARE", "CONFIRMED_SHARE"
                        ) VALUES (
                            :sid, 'DEMO', :sd, :oid, :ino, :pid, :ccy, :sorg, :ot, :zt,
                            :st, :odc, :olc, :odt, :rdt, :deliv, :conf, :dshare, :cshare
                        )
                        """
                    ),
                    {
                        "sid": f"snap-{idx}",
                        "sd": r.ORIGIN.strftime("%Y-%m-%d"),
                        "oid": r.VBELN,
                        "ino": r.POSNR,
                        "pid": r.PAYER,
                        "ccy": r.WAERK,
                        "sorg": r.VKORG,
                        "ot": r.AUART,
                        "zt": r.ZTERM,
                        "st": r.STATUS,
                        "odc": float(r.OPEN_DC),
                        "olc": float(r.OPEN_EUR),
                        "odt": r.ERDAT.strftime("%Y-%m-%d"),
                        "rdt": r.EDATU_T0.strftime("%Y-%m-%d"),
                        "deliv": 1 if r.IS_DELIVERED else 0,
                        "conf": 1 if r.IS_CONFIRMED else 0,
                        "dshare": r.DELIVERED_SHARE,
                        "cshare": r.CONFIRMED_SHARE,
                    },
                )
            for idx, r in enumerate(links.itertuples(index=False)):
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_DP_INVOICE_ORDER_LINK" (
                            "LINK_ID", "COMPANY_CODE", "ROOT_INVOICE_KEY", "ORDER_ID", "ITEM_NO", "ALLOC_SHARE"
                        ) VALUES (:lid, 'DEMO', :rk, :oid, :ino, :sh)
                        """
                    ),
                    {"lid": f"lnk-{idx}", "rk": r.ROOT_INVOICE_KEY, "oid": r.VBELN, "ino": r.POSNR, "sh": float(r.ALLOC_SHARE)},
                )
            for idx, r in enumerate(plan.itertuples(index=False)):
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_DP_DEMAND_PLAN" (
                            "PLAN_ID", "COMPANY_CODE", "SNAPSHOT_DATE", "PLAN_VERSION",
                            "SALES_ORG", "PLAN_MONTH", "PLAN_LC", "CURRENCY"
                        ) VALUES (:pid, 'DEMO', :sd, :ver, :sorg, :pm, :plc, :ccy)
                        """
                    ),
                    {
                        "pid": f"pl-{idx}",
                        "sd": r.SNAPSHOT_DATE.strftime("%Y-%m-%d"),
                        "ver": r.PLAN_VERSION,
                        "sorg": r.SALES_ORG,
                        "pm": r.TARGET_MONTH,
                        "plc": float(r.PLAN_EUR),
                        "ccy": r.CURRENCY,
                    },
                )
            for r in bank.itertuples(index=False):
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_DP_BANK_ACTUALS_MONTHLY" (
                            "COMPANY_CODE", "VALUE_MONTH", "CURRENCY", "ACTUAL_BANK_DC", "LINE_COUNT"
                        ) VALUES ('DEMO', :vm, :ccy, :amt, :cnt)
                        """
                    ),
                    {"vm": r.VALUE_MONTH, "ccy": r.CURRENCY, "amt": float(r.ACTUAL_BANK_DC), "cnt": int(r.LINE_COUNT)},
                )
            conn.execute(
                text(
                    """
                    INSERT INTO "ARCF_DP_PAYMENT_TERMS" ("PAYMENT_TERMS", "DAY_LIMIT", "DAYS_1", "DAYS_2", "DAYS_3", "COMPANY_CODE")
                    VALUES ('Z030', '00', '030', '000', '000', 'DEMO')
                    """
                )
            )
            for m_p, cut_ts in cutoff_map.items():
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_DP_CYCLE_CALENDAR" (
                            "COMPANY_CODE", "ORIGIN_CYCLE", "CUTOFF_DATE", "DOWNLOAD_DATE", "CUTOFF_MODE"
                        ) VALUES ('DEMO', :cyc, :cut, :dl, 'cut')
                        """
                    ),
                    {
                        "cyc": str(m_p),
                        "cut": cut_ts.strftime("%Y-%m-%d"),
                        "dl": (cut_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                    },
                )
            conn.execute(
                text(
                    """
                    INSERT INTO "ARCF_COMPANY_CONFIG" ("COMPANY_CODE", "BUSINESS_GROUP", "LOCAL_CURRENCY", "HEDGED_CURRENCIES")
                    VALUES ('DEMO', 'BG01', 'EUR', 'GBP')
                    """
                )
            )
            for ccy, rate in (("EUR", 1.0), ("GBP", 1.16)):
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_FX_RATE_MONTHLY" (
                            "COMPANY_CODE", "CCY", "LOCAL_CCY", "MONTH", "SOURCE",
                            "LOCAL_PER_UNIT", "METHOD", "N_OBS", "LOAD_BATCH_ID"
                        ) VALUES ('DEMO', :ccy, 'EUR', '2026-06', 'SAP_RATE_TABLE', :rate, 'DIRECT', 1, 'test-batch')
                        """
                    ),
                    {"ccy": ccy, "rate": rate},
                )

        class _FakeRPT(SAPRPTClient):
            def regress_frame(self, context, query, features, target, *, batch_rows=512, use_cache=None):
                self.stats["calls"] += 1
                return _mock_rpt_regress(context, query, features, target)

        fake_client = _FakeRPT(use_cache=False)
        res = run_forecast_cycle(
            origin_cycle="2026-06",
            company_code="DEMO",
            variant="PLAN_ORG",
            band_method="rms_student_t",
            with_unlinked=True,
            config=ForecastConfig(seeds=(1, 2)),
            rpt_client=fake_client,
        )
        assert res["lines_count"] == 8  # 4 horizons x 2 currencies
        assert res["org_detail_count"] >= 2
        assert res["drilldown_count"] >= 2
        assert fake_client.stats["calls"] > 0

        with get_engine().connect() as conn:
            assert conn.execute(text('SELECT COUNT(*) FROM "ARCF_FORECAST_RUNS"')).scalar() == 1
            assert conn.execute(text('SELECT COUNT(*) FROM "ARCF_FORECAST_LINES"')).scalar() == 8
            assert conn.execute(text('SELECT COUNT(*) FROM "ARCF_ORG_DETAIL"')).scalar() >= 2
            assert conn.execute(text('SELECT COUNT(*) FROM "ARCF_DRILLDOWN_ITEMS"')).scalar() >= 2
            assert conn.execute(text('SELECT COUNT(*) FROM "ARCF_SUBMISSIONS"')).scalar() == 1
    finally:
        reset_engine()
        reset_schema_ready()
