"""Layer C from the sales plan: factor per organisation, stale snapshots, split and stored detail.

Every invoice, plan figure and organisation below is invented to test one rule.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_layer_c_plan.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.db import repository as repo
from app.forecasting.layer_c import compute_layer_c_cycle
from app.forecasting.layer_c_history import (
    fx_eur_per_dc,
    invoice_frame,
    own_month_plan,
    plan_by_org,
    plan_role,
    plan_vs_real,
    planned_orgs_without_invoices,
    select_snapshot,
)
from app.forecasting.layer_c_plan import (
    W_TOTAL_ONLY,
    alpha_by_org,
    assemble_layer_c,
    estimate_weight_w,
    plan_based_layer_c,
    resolve_weight_w,
    split_plan_c,
)

D = pd.Timestamp


def _plan(*rows) -> pd.DataFrame:
    """Plan rows (snapshot, organisation, month, value) in EUR."""
    return pd.DataFrame(
        [dict(SNAPSHOT_DATE=s, PLAN_VERSION="900", SALES_ORG=o, TARGET_MONTH=m, PLAN_EUR=v, CURRENCY="EUR") for s, o, m, v in rows]
    )


def _invoices(*rows) -> pd.DataFrame:
    """Original invoices (key, organisation, posting date, currency, amount, amount in EUR)."""
    return pd.DataFrame(
        [
            dict(ROOT_INVOICE_KEY=k, SALES_ORG=o, BUDAT=D(d), CPUDT=D(d), WAERS=c, WRBTR=dc, DMBTR=eur, KUNNR="P1",
                 ITEM_ROLE="ROOT", IN_WINDOW=True)
            for k, o, d, c, dc, eur in rows
        ]
    )


def test_planned_org_without_invoices_counts_zero():
    """Two planned months and no invoices: two rows with ratio 0 (before, they disappeared)."""
    plan = plan_by_org(_plan(
        ("2026-01-10", "ORG1", "2026-01", 100.0), ("2026-02-10", "ORG1", "2026-02", 100.0),
        ("2026-01-10", "ORG2", "2026-01", 100.0), ("2026-02-10", "ORG2", "2026-02", 100.0),
    ))
    inv = invoice_frame(_invoices(("I1", "ORG1", "2026-01-20", "EUR", 80.0, 80.0), ("I2", "ORG1", "2026-02-20", "EUR", 120.0, 120.0)), None)
    table = plan_vs_real(own_month_plan(plan, "900"), inv, D("2026-03-25"))
    assert table[table["SALES_ORG"] == "ORG2"]["RATIO"].tolist() == [0.0, 0.0]
    factor = alpha_by_org(table, ["ORG2"], w=0.0).iloc[0]["ALPHA"]
    assert factor == 0.0


def test_month_without_own_snapshot_is_not_used():
    """March has no snapshot of its own: the February plan of March must not enter the factor."""
    plan = plan_by_org(_plan(
        ("2026-02-10", "ORG1", "2026-02", 100.0), ("2026-02-10", "ORG1", "2026-03", 100.0), ("2026-04-10", "ORG1", "2026-04", 100.0),
    ))
    assert own_month_plan(plan, "900")["MONTH"].tolist() == ["2026-02", "2026-04"]


def test_sales_org_is_compared_without_case_or_spaces():
    """' org1 ' in the plan and 'ORG1' in the invoices are the same organisation."""
    plan = plan_by_org(_plan(("2026-01-10", " org1 ", "2026-01", 100.0)))
    inv = invoice_frame(_invoices(("I1", "ORG1", "2026-01-20", "EUR", 80.0, 80.0)), None)
    assert plan_vs_real(own_month_plan(plan, "900"), inv, D("2026-02-25"))["RATIO"].tolist() == [0.8]
    assert planned_orgs_without_invoices(plan, inv) == []
    other = plan_by_org(_plan(("2026-01-10", "ORG7", "2026-01", 100.0)))
    assert planned_orgs_without_invoices(other, inv) == ["ORG7"]


def test_two_plan_currencies_are_an_error():
    """A plan in two currencies cannot be added up."""
    plan = _plan(("2026-01-10", "ORG1", "2026-01", 100.0), ("2026-01-10", "ORG2", "2026-01", 100.0))
    plan.loc[1, "CURRENCY"] = "GBP"
    with pytest.raises(ValueError, match="several currencies"):
        plan_by_org(plan)


def test_snapshot_all_zero_is_used():
    """A snapshot with plan 0 means the plan is 0; the previous snapshot must not replace it."""
    plan = plan_by_org(_plan(("2026-01-10", "ORG1", "2026-02", 100.0), ("2026-02-10", "ORG1", "2026-02", 0.0)))
    assert select_snapshot(plan, D("2026-02-25"), "2026-02", "900") == "2026-02-10"


def test_plan_role_follows_the_snapshot_month():
    """Same month = current, earlier month = flagged, none = back-run."""
    plan = plan_by_org(_plan(("2026-02-27", "ORG1", "2026-02", 1.0), ("2026-02-27", "ORG1", "2026-03", 1.0)))
    assert plan_role(plan, D("2026-02-28"), "2026-02", "900") == ("HEADLINE", "2026-02-27")
    assert plan_role(plan, D("2026-03-10"), "2026-03", "900") == ("FLAGGED", "2026-02-27")
    assert plan_role(plan, D("2026-01-20"), "2026-01", "900") == ("BACKFILL", None)


def test_factor_and_weight():
    """r_org 1.87 over 7 months, total 1.20, w = 3 gives 1.67; without history the factor is 1."""
    rows = [dict(MONTH=f"2026-{i + 1:02d}", SALES_ORG=o, PLAN_EUR=10.0, REAL_EUR=r, RATIO=r / 10.0)
            for o, r in (("ORG1", 18.7), ("ORG2", 5.3)) for i in range(7)]
    t = pd.DataFrame(rows)
    assert alpha_by_org(t, ["ORG1"], w=3.0).iloc[0]["ALPHA"] == pytest.approx(1.67, abs=0.01)
    assert alpha_by_org(t, ["ORG1"], w=W_TOTAL_ONLY).iloc[0]["ALPHA"] == pytest.approx(1.20)
    assert alpha_by_org(t, ["NEW"], w=3.0).iloc[0]["ALPHA_SOURCE"] == "TOTAL_NO_OWN_MONTHS"
    assert alpha_by_org(t.iloc[0:0], ["ORG1"], w=3.0).iloc[0]["ALPHA"] == 1.0
    assert estimate_weight_w(t[t["MONTH"] == "2026-01"], 3.0)[1]["W_SOURCE"] == "DEFAULT_FEW_MONTHS"
    assert resolve_weight_w(t, "0.5", 3.0)[0] == 0.5


def test_layer_c_is_never_negative():
    """Orders above the expected amount give layer C 0, marked as negative."""
    plan_cut = pd.DataFrame([dict(HORIZON_K=1, ISSUE_MONTH="2026-09", SALES_ORG="ORG1", PLAN_EUR=10.0,
                                  SNAPSHOT_DATE="2026-08-07", PLAN_VERSION="900", SNAPSHOT_AGE_DAYS=17)])
    alpha = pd.DataFrame([dict(SALES_ORG="ORG1", ALPHA=1.0, ALPHA_SOURCE="ORG_SHRUNK")])
    billed = pd.DataFrame([dict(SALES_ORG="ORG1", BILLED_EUR=99.0)])  # only counts for k = 0
    b = pd.DataFrame([dict(SALES_ORG="ORG1", HORIZON_K=1, B_EUR=25.0)])
    c = plan_based_layer_c(plan_cut, alpha, billed, b).iloc[0]
    assert (c["RAW_C_EUR"], c["C_EUR"], bool(c["NEGATIVE"]), c["BILLED_EUR"]) == (-15.0, 0.0, True, 0.0)


def _c0(*rows) -> pd.DataFrame:
    """Recent average rows (organisation, payer, currency, amount, amount in EUR) for k = 1."""
    return pd.DataFrame([dict(SALES_ORG=o, PAYER=p, WAERS=c, HORIZON_K=1, ISSUE_MONTH="2026-09", AMOUNT_DC=dc, AMOUNT_EUR=eur, SOURCE="C0")
                         for o, p, c, dc, eur in rows])


def test_plan_of_org_without_invoices_is_left_out():
    """ORG5 has no invoices: its 10 EUR are not spread over ORG1 and ORG9 (they were before)."""
    c0 = _c0(("ORG1", "P1", "GBP", 30.0, 36.0), ("ORG1", "P2", "EUR", 12.0, 12.0), ("ORG9", "P9", "EUR", 7.0, 7.0))
    c_org = pd.DataFrame([dict(SALES_ORG="ORG1", HORIZON_K=1, ISSUE_MONTH="2026-09", C_EUR=96.0),
                          dict(SALES_ORG="ORG5", HORIZON_K=1, ISSUE_MONTH="2026-09", C_EUR=10.0)])
    rows, unsplit = split_plan_c(c_org, c0, {"GBP": 1.2, "EUR": 1.0})
    assert rows["AMOUNT_EUR"].sum() == pytest.approx(96.0)
    assert rows.set_index("WAERS").loc["GBP", "AMOUNT_DC"] == pytest.approx(60.0)
    assert unsplit.to_dict("records") == [dict(SALES_ORG="ORG5", HORIZON_K=1, C_EUR=10.0)]
    assert rows["AMOUNT_EUR"].sum() + unsplit["C_EUR"].sum() == pytest.approx(c_org["C_EUR"].sum())
    final = assemble_layer_c(c0, rows, c_org)
    assert set(final.loc[final["SOURCE"] == "C0", "SALES_ORG"]) == {"ORG9"}


def test_fx_comes_from_recent_invoices():
    """The last 90 days win over the whole history."""
    inv = invoice_frame(_invoices(("I1", "O", "2025-01-10", "GBP", 100.0, 130.0), ("I2", "O", "2026-08-01", "GBP", 100.0, 115.0)), None)
    assert fx_eur_per_dc(inv, D("2026-08-24"))["GBP"] == pytest.approx(1.15)


def test_cycle_detail_has_plain_types_and_reports_the_unsplit_plan():
    """One organisation invoices, the other has a plan and no invoices."""
    plan = _plan(*[(f"2026-0{m}-05", o, f"2026-0{m + k}", 100.0) for m in (5, 6) for k in (0, 1) for o in ("ORG1", "ORG5")])
    billing = pd.DataFrame([dict(
        ORIGIN=D("2026-04-25"), CYCLE_MONTH="2026-04", HORIZON_K=1, TARGET_MONTH="2026-05", SALES_ORG="ORG1", PAYER="P1", WAERS="EUR",
        IN_B=False, AMOUNT_DC=50.0, AMOUNT_EUR=50.0, GROSS_DC=50.0, GROSS_EUR=50.0, REV_KNOWN_DATE=pd.NaT, LATE_ENTRY_DATE=D("2026-05-10"))])
    result = compute_layer_c_cycle(
        variant="PLAN_ORG", cycle_month="2026-06", cutoff=D("2026-06-25"), horizons=(0, 1), cycle_billing=billing, demand_plan=plan,
        invoices=_invoices(("I1", "ORG1", "2026-05-10", "EUR", 80.0, 80.0)), events=None, b_preds=pd.DataFrame(),
        payer_weights=pd.DataFrame(), open_items=pd.DataFrame(), plan_version="900", alpha_weight="0",
    )
    detail = {r["sales_org"]: r for r in result.org_detail}
    assert detail["ORG1"]["c_eur"] == pytest.approx(80.0) and detail["ORG1"]["unsplit_eur"] == 0.0
    assert detail["ORG5"]["alpha"] == 0.0 and detail["ORG5"]["c_eur"] == 0.0
    allowed = (str, int, float, bool, type(None))
    assert all(type(v) in allowed for r in result.org_detail for v in r.values())
    assert any("ORG5" in w for w in result.warnings)


def test_plan_org_without_snapshot_is_an_error():
    """Without a plan the cycle must not be stored as PLAN_ORG."""
    with pytest.raises(ValueError, match="No sales plan snapshot"):
        compute_layer_c_cycle(
            variant="PLAN_ORG", cycle_month="2026-06", cutoff=D("2026-06-25"), horizons=(1,), cycle_billing=pd.DataFrame(),
            demand_plan=pd.DataFrame(), invoices=_invoices(("I1", "O", "2026-05-10", "EUR", 1.0, 1.0)), events=None,
            b_preds=pd.DataFrame(), payer_weights=pd.DataFrame(), open_items=pd.DataFrame(), plan_version="900",
        )


def test_org_detail_is_stored_and_read_back():
    """The stored detail keeps the new columns and the screens get the amount that is in the forecast."""
    line = dict(target_month="2026-07", horizon=1, bg="BG", currency="EUR", is_hedged_fx=False, ai_open_invoices=1, ai_open_orders=1,
                ai_sales_plan=1, ai_unlinked_cash=0, ai_total_dc=3, ai_total_eur=3, fx_rate_to_eur=1, confidence_tier="Low", confidence_reason="-")
    detail = dict(sales_org="ORG5", horizon_k=1, issue_month="2026-07", plan_eur=100.0, alpha=0.5, alpha_source="ORG_SHRUNK",
                  expected_eur=50.0, b_eur=0.0, c_eur=50.0, unsplit_eur=20.0, raw_c_eur=50.0, billed_eur=0.0, is_negative=False,
                  plan_version="900", n_months=2, r_org=0.5, r_total=None, w=0.0, ratio_sd=None,
                  snapshot_date="2026-06-05", snapshot_age_days=20)
    repo.save_new_forecast_run(
        run_meta=dict(origin_cycle="2026-06", company_code="DEMO", bg="BG", variant="PLAN_ORG", band_method="rms_student_t",
                      with_unlinked=True, cutoff_date="2026-06-25", download_date="2026-06-26", plan_role="HEADLINE"),
        lines=[line], actor_user="t", actor_role="hedge_manager", sync_open_draft=False, org_detail=[detail],
    )
    row = repo.get_org_detail("2026-06")[0]
    assert row["unsplit_eur"] == 20.0 and row["forecast_c_eur"] == 30.0 and row["plan_version"] == "900"


def test_plan_load_reports_totals_and_missing_provider_filter():
    """The ETL says the total of each snapshot and warns when plans of several providers may be added up."""
    from bdc_etl_reference.config import EtlConfig
    from bdc_etl_reference.demand_plan import plan_load_messages

    plan = pd.DataFrame([dict(SNAPSHOT_DATE="2026-08-07", PLAN_VERSION="900", CURRENCY="EUR", PLAN_LC=v) for v in (1000.0, 500.0)])
    messages = plan_load_messages(plan, EtlConfig(company_code="DEMO"))
    assert messages[0].startswith("WARNING") and "1,500 EUR" in messages[1]
    assert len(plan_load_messages(plan, EtlConfig(company_code="DEMO", demand_plan_providers=("P1",)))) == 1
