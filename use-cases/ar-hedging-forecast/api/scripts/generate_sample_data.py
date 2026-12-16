"""Generate compact, 100% synthetic ``api/sample_data/*.csv.gz`` bundle for HANA seeding.

Produces both:
1. Canonical ERP-fact Data Products (``ARCF_DP_*`` + ``ARCF_FX_RATE_MONTHLY``) representing
   what SAP BDC / Datasphere / Databricks delivers in production — enough history (2025-07
   through 2026-08 across 7 currencies) to run the real multi-horizon SAP-RPT-1.6 pipeline
   end-to-end via the UI button or ``python -m app.forecasting.run_cycle``.
2. Pre-seeded Workbench cycles (``ARCF_*``) covering ``2026-01``..``2026-08`` so the UI
   boots immediately with historical accuracy charts, calibrated bands, drill-down, sales-org
   detail, bank evidence, and an open ``2026-08`` DRAFT submission.

All amounts, accounts, sales orgs, and bank references are 100% synthetic (fixed RNG seed).

Usage (from repository root):
    PYTHONPATH=api python3 api/scripts/generate_sample_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "api" / "sample_data"

CURRENCIES = ("EUR", "CHF", "DKK", "GBP", "NOK", "SEK", "USD")
FX_CURRENCIES = ("CHF", "DKK", "GBP", "NOK", "SEK", "USD")
FX_RATES: Dict[str, float] = {
    "EUR": 1.0,
    "CHF": 1.075,
    "DKK": 0.134,
    "GBP": 1.165,
    "NOK": 0.086,
    "SEK": 0.088,
    "USD": 0.915,
}
BASE_MONTHLY_EUR: Dict[str, float] = {
    "EUR": 4_200_000.0,
    "GBP": 1_850_000.0,
    "CHF": 1_250_000.0,
    "USD": 1_600_000.0,
    "SEK": 720_000.0,
    "DKK": 540_000.0,
    "NOK": 480_000.0,
}
SALES_ORGS = ("SO01", "SO02", "SO03")
CCY_TO_ORG: Dict[str, str] = {
    "EUR": "SO01",
    "DKK": "SO01",
    "GBP": "SO02",
    "USD": "SO02",
    "CHF": "SO03",
    "SEK": "SO03",
    "NOK": "SO03",
}


def generate_bundle(out_dir: Path = DEFAULT_OUT_DIR, company_code: str = "DEMO", bg: str = "BG01") -> Dict[str, int]:
    """Generate all synthetic ``.csv.gz`` files into ``out_dir`` and return row counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261201)
    co = company_code.upper()

    # 1. FX rates across 2025-01..2026-12
    fx_rows = []
    for m in pd.period_range("2025-01", "2026-12", freq="M"):
        m_str = str(m)
        for ccy in CURRENCIES:
            if ccy == "EUR":
                continue
            drift = 1.0 + float(rng.normal(0.0, 0.008))
            fx_rows.append(
                {
                    "COMPANY_CODE": co,
                    "CCY": ccy,
                    "LOCAL_CCY": "EUR",
                    "MONTH": m_str,
                    "SOURCE": "SAP_RATE_TABLE",
                    "BASE_RATE_TYPE": "M",
                    "EFFECTIVE_RATE_TYPE": "M",
                    "LOCAL_PER_UNIT": round(FX_RATES[ccy] * drift, 6),
                    "VALID_FROM": f"{m_str}-01",
                    "METHOD": "DIRECT_PAIR",
                    "N_OBS": 30,
                    "LOAD_BATCH_ID": "sample-seed-batch",
                }
            )
    fx_df = pd.DataFrame(fx_rows)
    fx_lookup = {(r.CCY, r.MONTH): float(r.LOCAL_PER_UNIT) for r in fx_df.itertuples(index=False)}
    for m in pd.period_range("2025-01", "2026-12", freq="M"):
        fx_lookup[("EUR", str(m))] = 1.0

    # 2. Canonical ERP-fact Data Products (2025-07..2026-08 = 14 months)
    dp_months = pd.period_range("2025-07", "2026-08", freq="M")
    calendar_rows = []
    inv_rows = []
    ev_rows = []
    credit_rows = []
    snap_rows = []
    link_rows = []
    plan_rows = []
    bank_rows = []
    cust_terms_rows = []

    # 3 synthetic accounts per currency (2 large >= 100k EUR, 1 small -> SMALL_CUSTOMERS)
    accounts_by_ccy: Dict[str, List[str]] = {}
    acct_seq = 1
    for ccy in CURRENCIES:
        accounts_by_ccy[ccy] = []
        for _ in range(3):
            acct_id = f"CUST{acct_seq:04d}"
            acct_seq += 1
            accounts_by_ccy[ccy].append(acct_id)
            cust_terms_rows.append({"COMPANY_CODE": co, "CUSTOMER_ID": acct_id, "PAYMENT_TERMS": "Z030"})

    payment_terms_df = pd.DataFrame(
        [
            {"PAYMENT_TERMS": "Z015", "DAY_LIMIT": "00", "BASELINE_RULE": "B", "FIXED_DAY": "00", "ADD_MONTHS": "0", "DAYS_1": "15", "DAYS_2": "0", "DAYS_3": "0", "FIXED_DAY_1": "0", "ADD_MONTHS_1": "0"},
            {"PAYMENT_TERMS": "Z030", "DAY_LIMIT": "00", "BASELINE_RULE": "B", "FIXED_DAY": "00", "ADD_MONTHS": "0", "DAYS_1": "30", "DAYS_2": "0", "DAYS_3": "0", "FIXED_DAY_1": "0", "ADD_MONTHS_1": "0"},
            {"PAYMENT_TERMS": "Z045", "DAY_LIMIT": "00", "BASELINE_RULE": "B", "FIXED_DAY": "00", "ADD_MONTHS": "0", "DAYS_1": "45", "DAYS_2": "0", "DAYS_3": "0", "FIXED_DAY_1": "0", "ADD_MONTHS_1": "0"},
        ]
    ).assign(COMPANY_CODE=co)

    ev_idx = 0
    cr_idx = 0
    snap_idx = 0
    lnk_idx = 0
    pl_idx = 0
    last_cut_ts = pd.Timestamp("2026-08-24")

    for m in dp_months:
        m_str = str(m)
        cut_ts = pd.Timestamp(f"{m_str}-24")
        dl_ts = pd.Timestamp(f"{m_str}-25")
        calendar_rows.append(
            {
                "COMPANY_CODE": co,
                "ORIGIN_CYCLE": m_str,
                "CUTOFF_DATE": cut_ts.strftime("%Y-%m-%d"),
                "DOWNLOAD_DATE": dl_ts.strftime("%Y-%m-%d"),
                "CUTOFF_MODE": "cut",
            }
        )

        # Demand plan snapshot published on day 10 covering m..m+4
        snap_dt = f"{m_str}-10"
        if m >= pd.Period("2026-01", "M"):
            for k in range(0, 5):
                tm_str = str(m + k)
                for sorg in SALES_ORGS:
                    org_base = sum(v for c, v in BASE_MONTHLY_EUR.items() if CCY_TO_ORG[c] == sorg)
                    plan_rows.append(
                        {
                            "PLAN_ID": f"pl-{pl_idx}",
                            "COMPANY_CODE": co,
                            "SNAPSHOT_DATE": snap_dt,
                            "PLAN_VERSION": "900",
                            "SALES_ORG": sorg,
                            "PLAN_MONTH": tm_str,
                            "PLAN_LC": round(org_base * float(rng.uniform(0.92, 1.08)), 2),
                            "CURRENCY": "EUR",
                        }
                    )
                    pl_idx += 1

        for ccy in CURRENCIES:
            fx = fx_lookup[(ccy, m_str)]
            sorg = CCY_TO_ORG[ccy]
            base_eur = BASE_MONTHLY_EUR[ccy]
            weights = (0.50, 0.36, 0.14)
            month_bank_dc = 0.0

            for acct, w in zip(accounts_by_ccy[ccy], weights):
                for suffix, day in (("M", 12), ("T", 27)):
                    share = 0.72 if suffix == "M" else 0.28
                    amt_eur = round(base_eur * w * share * float(rng.uniform(0.88, 1.12)), 2)
                    amt_dc = round(amt_eur / fx, 2)
                    inv_key = f"{co}-{m_str}-{acct}-{suffix}"
                    post_dt = pd.Timestamp(f"{m_str}-{day:02d}")
                    due_dt = post_dt + pd.Timedelta(days=30)
                    pay_lag = 1 if suffix == "M" else 2
                    pay_dt = pd.Timestamp(f"{m + pay_lag}-14")
                    is_paid = pay_dt <= last_cut_ts

                    inv_rows.append(
                        {
                            "ITEM_KEY": inv_key,
                            "ROOT_INVOICE_KEY": inv_key,
                            "COMPANY_CODE": co,
                            "CUSTOMER_ID": acct,
                            "CURRENCY": ccy,
                            "POSTING_DATE": post_dt.strftime("%Y-%m-%d"),
                            "ENTRY_DATE": post_dt.strftime("%Y-%m-%d"),
                            "DOCUMENT_DATE": post_dt.strftime("%Y-%m-%d"),
                            "CLEARING_DATE": (pay_dt + pd.Timedelta(days=2)).strftime("%Y-%m-%d") if is_paid else None,
                            "NET_DUE_DATE": due_dt.strftime("%Y-%m-%d"),
                            "PAYMENT_TERMS": "Z030",
                            "AMOUNT_DC": amt_dc,
                            "AMOUNT_LC": amt_eur,
                            "ITEM_ROLE": "ROOT",
                            "IS_REVERSED": 0,
                            "IN_WINDOW": 1,
                            "SALES_ORG": sorg,
                            "SOLD_TO": acct,
                            "DIST_CHANNEL": "10",
                            "DIVISION": "01",
                        }
                    )

                    if is_paid:
                        cr_ratio = 0.04
                        paid_dc = round(amt_dc * (1.0 - cr_ratio), 2)
                        paid_eur = round(amt_eur * (1.0 - cr_ratio), 2)
                        ev_rows.append(
                            {
                                "EVENT_ID": f"ev-{ev_idx}",
                                "COMPANY_CODE": co,
                                "ROOT_INVOICE_KEY": inv_key,
                                "EVENT_TYPE": "FULL",
                                "LABEL_SOURCE": "DIRECT",
                                "EVENT_DATE": pay_dt.strftime("%Y-%m-%d"),
                                "KNOWN_DATE": (pay_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                                "PAID_AMOUNT_DC": paid_dc,
                                "PAID_AMOUNT_LC": paid_eur,
                            }
                        )
                        ev_idx += 1
                        if suffix == "M":
                            credit_rows.append(
                                {
                                    "ALLOC_ID": f"cr-{cr_idx}",
                                    "COMPANY_CODE": co,
                                    "ROOT_INVOICE_KEY": inv_key,
                                    "KNOWN_DATE": (post_dt + pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                                    "CREDIT_AMOUNT_DC": round(amt_dc * cr_ratio, 2),
                                    "CREDIT_AMOUNT_LC": round(amt_eur * cr_ratio, 2),
                                }
                            )
                            cr_idx += 1

                    # Link mid-month invoice to open order from prior cut
                    if suffix == "M":
                        link_rows.append(
                            {
                                "LINK_ID": f"lnk-{lnk_idx}",
                                "COMPANY_CODE": co,
                                "ROOT_INVOICE_KEY": inv_key,
                                "ORDER_ID": f"ORD-{m - 1}-{acct}",
                                "ITEM_NO": "000010",
                                "ALLOC_SHARE": 1.0,
                            }
                        )
                        lnk_idx += 1

                # Open sales order snapshot at cut
                ord_eur = round(base_eur * w * 0.70 * float(rng.uniform(0.90, 1.10)), 2)
                ord_dc = round(ord_eur / fx, 2)
                snap_rows.append(
                    {
                        "SNAPSHOT_ID": f"snap-{snap_idx}",
                        "COMPANY_CODE": co,
                        "SNAPSHOT_DATE": cut_ts.strftime("%Y-%m-%d"),
                        "ORDER_ID": f"ORD-{m_str}-{acct}",
                        "ITEM_NO": "000010",
                        "PAYER_ID": acct,
                        "CURRENCY": ccy,
                        "SALES_ORG": sorg,
                        "ORDER_TYPE": "STD",
                        "PAYMENT_TERMS": "Z030",
                        "STATUS": "EDATU_H1",
                        "OPEN_DC": ord_dc,
                        "OPEN_LC": ord_eur,
                        "ORDER_DATE": (cut_ts - pd.Timedelta(days=12)).strftime("%Y-%m-%d"),
                        "REQ_DELIVERY_DATE": (cut_ts + pd.Timedelta(days=18)).strftime("%Y-%m-%d"),
                        "IS_DELIVERED": 0,
                        "IS_CONFIRMED": 1,
                        "DELIVERED_SHARE": 0.0,
                        "CONFIRMED_SHARE": 1.0,
                    }
                )
                snap_idx += 1
                month_bank_dc += round((base_eur * w * float(rng.uniform(0.93, 1.05))) / fx, 2)

            bank_rows.append(
                {
                    "COMPANY_CODE": co,
                    "VALUE_MONTH": m_str,
                    "CURRENCY": ccy,
                    "ACTUAL_BANK_DC": round(month_bank_dc, 2),
                    "LINE_COUNT": 24,
                }
            )

    bank_lookup = {(r["VALUE_MONTH"], r["CURRENCY"]): float(r["ACTUAL_BANK_DC"]) for r in bank_rows}

    # 3. Pre-seeded ARCF_* cycles (2026-01..2026-06 + 2026-07 MODEL_F_EOM + active 2026-08)
    # Matches exact 8 runs, 7 submissions, 196 forecast lines structure.
    runs_rows = []
    lines_rows = []
    subs_rows = []
    sub_lines_rows = []
    org_detail_rows = []
    drilldown_rows = []
    baseline_rows = []

    cycle_specs = [
        ("2026-01", "PLAN_ORG", "INITIAL_SEED", "HEADLINE", "2026-01-10", (1, 2, 3, 4), True),
        ("2026-02", "PLAN_ORG", "INITIAL_SEED", "HEADLINE", "2026-02-10", (1, 2, 3, 4), True),
        ("2026-03", "PLAN_ORG", "INITIAL_SEED", "FLAGGED", "2026-02-10", (1, 2, 3, 4), True),
        ("2026-04", "PLAN_ORG", "INITIAL_SEED", "HEADLINE", "2026-04-10", (1, 2, 3, 4), True),
        ("2026-05", "PLAN_ORG", "INITIAL_SEED", "HEADLINE", "2026-05-10", (1, 2, 3, 4), True),
        ("2026-06", "PLAN_ORG", "INITIAL_SEED", "HEADLINE", "2026-06-10", (1, 2, 3, 4), True),
        ("2026-07", "MODEL_F_EOM", "HISTORICAL_AI_ONLY", "NONE", None, (1, 2), False),
        ("2026-08", "PLAN_ORG", "INITIAL_SEED", "HEADLINE", "2026-08-10", (1, 2), True),
    ]

    for cyc, variant, run_type, plan_role, plan_snap, horizons, has_sub in cycle_specs:
        is_active = cyc == "2026-08"
        is_eom = variant == "MODEL_F_EOM"
        run_id = f"seed-run-{cyc}"
        cut_str = f"{cyc}-31" if is_eom else f"{cyc}-24"
        dl_str = f"{cyc}-31" if is_eom else f"{cyc}-25"

        runs_rows.append(
            {
                "RUN_ID": run_id,
                "ORIGIN_CYCLE": cyc,
                "COMPANY_CODE": co,
                "BG": bg,
                "VARIANT": variant,
                "BAND_METHOD": "rms_student_t",
                "WITH_UNLINKED": 0 if is_eom else 1,
                "CUTOFF_DATE": cut_str,
                "DOWNLOAD_DATE": dl_str,
                "PLAN_ROLE": plan_role,
                "PLAN_SNAPSHOT_DATE": plan_snap,
                "RUN_TYPE": run_type,
                "STATUS": "ACTIVE",
                "IS_LATEST": 1,
                "TRIGGERED_BY": "system-seed",
            }
        )

        sub_id = f"seed-sub-{cyc}"
        if has_sub:
            subs_rows.append(
                {
                    "SUBMISSION_ID": sub_id,
                    "ORIGIN_CYCLE": cyc,
                    "COMPANY_CODE": co,
                    "BG": bg,
                    "RUN_ID": run_id,
                    "VERSION_NO": 1,
                    "STATUS": "DRAFT" if is_active else "CLOSED_HISTORICAL",
                    "OWNER_USER": "business-partner" if is_active else "historical-fbl5n",
                    "IS_CURRENT": 1,
                }
            )

        cyc_p = pd.Period(cyc, "M")
        cyc_idx = int(cyc_p.month)
        for h in horizons:
            tm = str(cyc_p + h)
            for ccy in CURRENCIES:
                fx = fx_lookup[(ccy, cyc)]
                base_dc = BASE_MONTHLY_EUR[ccy] / fx
                noise = float(rng.uniform(0.94, 1.06))
                # Realistic mild historical over-forecast drift on CHF so the Monitoring
                # over-hedging drift alert is exercisable out of the box.
                if ccy == "CHF" and not is_active and h == 1:
                    noise *= 1.18
                if h == 1:
                    a_dc = round(base_dc * 0.56 * noise, 2)
                    b_dc = round(base_dc * 0.24 * noise, 2)
                    c_dc = round(base_dc * 0.14 * noise, 2)
                else:
                    a_dc = round(base_dc * max(0.08, 0.30 - 0.08 * h) * noise, 2)
                    b_dc = round(base_dc * 0.32 * noise, 2)
                    c_dc = round(base_dc * 0.36 * noise, 2)
                u_dc = 0.0 if is_eom else round(base_dc * 0.06, 2)
                tot_dc = round(a_dc + b_dc + c_dc + u_dc, 2)
                tot_eur = round(tot_dc * fx, 2)

                ind_sd = round(tot_dc * (0.09 + 0.025 * (h - 1)), 2)
                if cyc in ("2026-01", "2026-02"):
                    k_src, k_fac, n_ex = "PRIOR", 1.25, 0
                elif is_eom:
                    k_src, k_fac, n_ex = "EOM_ROLLING", 1.12, 3
                elif cyc_idx >= 6 and h == 1:
                    k_src, k_fac, n_ex = "EXACT", 1.08, min(cyc_idx - 2, 5)
                else:
                    k_src, k_fac, n_ex = "SHRUNK_EXACT", 1.18, max(1, cyc_idx - 3)
                hw80 = round(ind_sd * k_fac * 1.45, 2)
                p10 = round(max(0.0, tot_dc - hw80), 2)
                p33 = round(max(p10, tot_dc - hw80 * 0.34), 2)
                p90 = round(tot_dc + hw80, 2)

                fbl_dc = round(tot_dc * float(rng.uniform(0.86, 1.16)), 2) if (has_sub and not is_active and h == 1 and ccy != "EUR") else None
                ai_inv = round((b_dc + c_dc) * 1.15, 2) if not is_eom else None
                bp_hist = round(ai_inv * float(rng.uniform(0.90, 1.10)), 2) if (has_sub and not is_active and h == 1 and ai_inv is not None) else None

                if fbl_dc is not None or bp_hist is not None:
                    baseline_rows.append(
                        {
                            "COMPANY_CODE": co, "ORIGIN_CYCLE": cyc, "CURRENCY": ccy, "RECEIPTS_DC": fbl_dc,
                            "EXPECTED_INVOICES_DC": bp_hist, "SOURCE": "synthetic",
                        }
                    )

                rel_w = hw80 / max(tot_dc, 1.0)
                ctier = "High" if rel_w <= 0.20 else ("Medium" if rel_w <= 0.35 else "Low")
                creason = f"Calibrated P10–P90 range (±{rel_w * 100:.1f}% of forecast)."

                lines_rows.append(
                    {
                        "LINE_ID": f"seed-ln-{cyc}-h{h}-{ccy}",
                        "RUN_ID": run_id,
                        "ORIGIN_CYCLE": cyc,
                        "TARGET_MONTH": tm,
                        "HORIZON": h,
                        "COMPANY_CODE": co,
                        "BG": bg,
                        "CURRENCY": ccy,
                        "IS_HEDGED_FX": 1 if ccy in FX_CURRENCIES else 0,
                        "AI_OPEN_INVOICES": a_dc,
                        "AI_OPEN_ORDERS": b_dc,
                        "AI_SALES_PLAN": c_dc,
                        "AI_UNLINKED_CASH": u_dc,
                        "AI_TOTAL_DC": tot_dc,
                        "AI_TOTAL_EUR": tot_eur,
                        "FX_RATE_TO_EUR": fx,
                        "P10_DC": p10,
                        "P33_DC": p33,
                        "P50_DC": tot_dc,
                        "P90_DC": p90,
                        "HALF_WIDTH_80_DC": hw80,
                        "IND_SD_DC": ind_sd,
                        "CONFIDENCE_TIER": ctier,
                        "CONFIDENCE_REASON": creason,
                        "SHARE_VAR_A": 0.42,
                        "SHARE_VAR_F_RATE": 0.24,
                        "SHARE_VAR_F_VOL_B": 0.12,
                        "SHARE_VAR_F_VOL_C": 0.16,
                        "SHARE_VAR_U": 0.0 if is_eom else 0.06,
                        "AI_INVOICES_DC": ai_inv,
                        "BAND_K_SOURCE": k_src,
                        "BAND_K_FACTOR": k_fac,
                        "BAND_N_PAST_EXACT": n_ex,
                        "BAND_N_PAST_DONOR": 0,
                    }
                )

                if has_sub and h == 1:
                    if is_active:
                        bp_val, delta, dpct, edited, reason, src = tot_dc, 0.0, 0.0, 0, None, "AI_PREFILLED"
                        bp_inv, inv_src, inv_reason = ai_inv, "AI_PREFILLED", None
                    elif fbl_dc is not None:
                        bp_val = fbl_dc
                        delta = round(bp_val - tot_dc, 2)
                        dpct = round((delta / tot_dc) * 100.0, 2) if tot_dc > 0 else 0.0
                        edited = 1 if abs(delta) >= 0.01 else 0
                        reason = "Legacy baseline submission (pre-AI process)"
                        src = "HISTORICAL_FBL5N"
                        bp_inv, inv_src = bp_hist, "HISTORICAL_FBL5N"
                        inv_reason = "Historical BP invoice postings (pre-AI process)" if bp_inv != ai_inv else None
                    else:
                        bp_val, delta, dpct, edited, reason, src = tot_dc, 0.0, 0.0, 0, None, "AI_PREFILLED"
                        bp_inv, inv_src = bp_hist, "HISTORICAL_FBL5N"
                        inv_reason = "Historical BP invoice postings (pre-AI process)" if bp_inv != ai_inv else None

                    sub_lines_rows.append(
                        {
                            "SUB_LINE_ID": f"seed-sl-{cyc}-{ccy}",
                            "SUBMISSION_ID": sub_id,
                            "CURRENCY": ccy,
                            "HORIZON": 1,
                            "TARGET_MONTH": tm,
                            "AI_BASELINE_DC": tot_dc,
                            "BP_VALUE_DC": bp_val,
                            "BP_DELTA_DC": delta,
                            "BP_DELTA_PCT": dpct,
                            "IS_EDITED": edited,
                            "BP_REASON": reason,
                            "EDIT_SOURCE": src,
                            "EDITED_BY": "historical-fbl5n" if edited else None,
                            "AI_INVOICES_DC": ai_inv,
                            "BP_INVOICES_DC": bp_inv,
                            "BP_INVOICES_REASON": inv_reason,
                            "INVOICES_EDIT_SOURCE": inv_src,
                            "INVOICES_EDITED_BY": "historical-fbl5n" if (not is_active and inv_reason) else None,
                        }
                    )

        # Sales org detail for planned cycles
        if has_sub:
            for k in (1, 2):
                im = str(cyc_p + k)
                for sorg in SALES_ORGS:
                    org_base = sum(v for c, v in BASE_MONTHLY_EUR.items() if CCY_TO_ORG[c] == sorg)
                    alpha = round(float(rng.uniform(0.95, 1.08)), 4)
                    expected = round(org_base * alpha, 2)
                    b_eur = round(expected * 0.55, 2)
                    c_eur = round(max(0.0, expected - b_eur), 2)
                    org_detail_rows.append(
                        {
                            "DETAIL_ID": f"seed-od-{cyc}-{sorg}-k{k}",
                            "ORIGIN_CYCLE": cyc,
                            "SALES_ORG": sorg,
                            "HORIZON_K": k,
                            "ISSUE_MONTH": im,
                            "PLAN_EUR": round(org_base, 2),
                            "ALPHA": alpha,
                            "ALPHA_SOURCE": "ORG_SHRUNK",
                            "EXPECTED_EUR": expected,
                            "B_EUR": b_eur,
                            "C_EUR": c_eur,
                            "SNAPSHOT_DATE": plan_snap,
                            "SNAPSHOT_AGE_DAYS": 14 if plan_role == "HEADLINE" else 42,
                            "UNSPLIT_EUR": 0.0,
                            "COMPANY_CODE": co,
                            "RUN_ID": run_id,
                        }
                    )

    # Top open-invoice drilldown items for active cycle 2026-08
    for ccy in CURRENCIES:
        fx = fx_lookup[(ccy, "2026-08")]
        total_dc = round((BASE_MONTHLY_EUR[ccy] * 0.85) / fx, 2)
        for rank, (acct, share) in enumerate(zip(accounts_by_ccy[ccy][:2], (0.52, 0.34)), start=1):
            open_dc = round(total_dc * share, 2)
            drilldown_rows.append(
                {
                    "ITEM_ID": f"seed-dd-2026-08-{ccy}-{rank}",
                    "ORIGIN_CYCLE": "2026-08",
                    "COMPANY_CODE": co,
                    "CURRENCY": ccy,
                    "LAYER": "OPEN_INVOICES",
                    "ACCOUNT_ID": acct,
                    "ITEM_COUNT": 8 + rank * 3,
                    "OPEN_AMOUNT_DC": open_dc,
                    "OPEN_AMOUNT_EUR": round(open_dc * fx, 2),
                    "PREDICTED_H1_DC": round(open_dc * 0.62, 2),
                    "AVG_PAYMENT_DELAY_DAYS": round(2.5 + rank * 1.2, 1),
                    "SHARE_OF_LAYER_PCT": round(share * 100.0, 2),
                }
            )

    # Synthetic unlinked bank evidence rows (24 records across 12 months)
    bank_ev_rows = []
    for idx, m in enumerate(pd.period_range("2025-09", "2026-08", freq="M"), start=1):
        m_str = str(m)
        bank_ev_rows.append(
            {
                "EVIDENCE_ID": f"seed-ev-gl-{idx}",
                "COMPANY_CODE": co,
                "VALUE_DATE": f"{m_str}-18",
                "VALUE_MONTH": m_str,
                "CURRENCY": "EUR",
                "AMOUNT_DC": round(160_000.0 + idx * 8_500.0, 2),
                "HOUSE_BANK": "HB001",
                "ACCOUNT_ID": "EUR01",
                "GL_ACCOUNT": "3020000",
                "STATEMENT_NO": 100 + idx,
                "BANK_POSTING_DOC": f"91000{idx:04d}",
                "CUSTOMER_DOC_IN_BANK": None,
                "EVIDENCE_CLASS": "GL_ONLY_NO_CUSTOMER_DOC",
                "INCLUDED_IN_ACTUALS": 0,
                "NOTES": "Trade-finance G/L credit without customer document reference; excluded from customer actuals.",
            }
        )
        bank_ev_rows.append(
            {
                "EVIDENCE_ID": f"seed-ev-ln-{idx}",
                "COMPANY_CODE": co,
                "VALUE_DATE": f"{m_str}-22",
                "VALUE_MONTH": m_str,
                "CURRENCY": "EUR",
                "AMOUNT_DC": round(210_000.0 + idx * 6_000.0, 2),
                "HOUSE_BANK": "HB001",
                "ACCOUNT_ID": "EUR01",
                "GL_ACCOUNT": "3020000",
                "STATEMENT_NO": 200 + idx,
                "BANK_POSTING_DOC": f"92000{idx:04d}",
                "CUSTOMER_DOC_IN_BANK": f"14000{idx:04d}",
                "EVIDENCE_CLASS": "LINKED_CUSTOMER_RECEIPT",
                "INCLUDED_IN_ACTUALS": 1,
                "NOTES": "Bank credit posted directly to customer account.",
            }
        )
    bank_evidence_df = pd.DataFrame(bank_ev_rows)

    frames = {
        "fx_rate_monthly.csv.gz": fx_df,
        "dp_invoice.csv.gz": pd.DataFrame(inv_rows),
        "dp_payment_event.csv.gz": pd.DataFrame(ev_rows),
        "dp_credit_allocation.csv.gz": pd.DataFrame(credit_rows),
        "dp_open_order_snapshot.csv.gz": pd.DataFrame(snap_rows),
        "dp_invoice_order_link.csv.gz": pd.DataFrame(link_rows),
        "dp_demand_plan.csv.gz": pd.DataFrame(plan_rows),
        "dp_bank_actuals_monthly.csv.gz": pd.DataFrame(bank_rows),
        "dp_customer_terms.csv.gz": pd.DataFrame(cust_terms_rows),
        "dp_payment_terms.csv.gz": payment_terms_df,
        "dp_cycle_calendar.csv.gz": pd.DataFrame(calendar_rows),
        "dp_load_log.csv.gz": pd.DataFrame(
            [
                {"COMPANY_CODE": co, "LOAD_ID": "sample-load", "STEP": step, "STATUS": "COMPLETED", "STARTED_AT": "2026-09-01 06:00:00",
                 "FINISHED_AT": "2026-09-01 06:05:00", "DATA_UNTIL": "2026-08-31", "ROWS_WRITTEN": None, "CONTROLS": None}
                for step in ("fi", "sd", "plan", "fx")
            ]
        ),
        "arcf_company_config.csv.gz": pd.DataFrame(
            [{"COMPANY_CODE": co, "BUSINESS_GROUP": bg, "LOCAL_CURRENCY": "EUR", "HEDGED_CURRENCIES": ",".join(FX_CURRENCIES)}]
        ),
        "arcf_baseline_exposure.csv.gz": pd.DataFrame(baseline_rows),
        "arcf_runs.csv.gz": pd.DataFrame(runs_rows),
        "arcf_lines.csv.gz": pd.DataFrame(lines_rows),
        "arcf_submissions.csv.gz": pd.DataFrame(subs_rows),
        "arcf_submission_lines.csv.gz": pd.DataFrame(sub_lines_rows),
        "arcf_org_detail.csv.gz": pd.DataFrame(org_detail_rows),
        "arcf_drilldown_items.csv.gz": pd.DataFrame(drilldown_rows),
        "arcf_bank_evidence.csv.gz": bank_evidence_df,
    }

    counts: Dict[str, int] = {}
    for fname, df in frames.items():
        path = out_dir / fname
        df.to_csv(path, index=False, compression="gzip")
        counts[fname] = len(df)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic api/sample_data/*.csv.gz bundle.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--company-code", default="DEMO")
    parser.add_argument("--bg", default="BG01")
    args = parser.parse_args()
    counts = generate_bundle(args.out_dir, company_code=args.company_code, bg=args.bg)
    total_bytes = sum(p.stat().st_size for p in args.out_dir.glob("*.csv.gz"))
    print(f"Generated {len(counts)} sample files in {args.out_dir} ({total_bytes / 1024:.1f} KB total):")
    for k, v in counts.items():
        print(f"  {k}: {v:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
