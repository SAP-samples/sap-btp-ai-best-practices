"""End-to-end test: completely empty DB + synthetic raw SAP extracts -> all 10 ARCF_DP_* + FX -> RPT forecast."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path
from typing import Dict

import pandas as pd
import pytest
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
API_DIR = REPO_ROOT / "api"
for p in (str(REPO_ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.db.connection import get_engine, is_sqlite_engine, reset_engine  # noqa: E402
from app.db.schema import DP_TABLE_NAMES, ensure_hana_ready, reset_schema_ready  # noqa: E402
from app.forecasting.engine import run_forecast_cycle  # noqa: E402
from app.forecasting.hana_sources import (  # noqa: E402
    check_dp_readiness,
    fetch_data_until,
    fetch_dp_credit_allocations,
    fetch_dp_demand_plan,
    fetch_dp_invoice_order_links,
    fetch_dp_invoices,
    fetch_dp_open_order_snapshots,
    fetch_dp_payment_events,
    fetch_load_log,
)
from bdc_etl_reference.build_data_products import run_build_data_products  # noqa: E402
from bdc_etl_reference.config import EtlConfig  # noqa: E402


def _write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=columns) if columns else pd.DataFrame(rows)
    df.to_csv(path, index=False)


def _create_synthetic_raw_extracts(base_dir: Path, co: str = "DEMO") -> Dict[str, Path]:
    """Create minimal but complete raw SAP ECC + BW + FX extracts covering all ETL rules."""
    actuals = base_dir / "actuals"
    forecast_dir = base_dir / "forecast"
    fx_dir = actuals / "fx_rates"
    calendar_csv = base_dir / "calendar.csv"

    # Customers: C1, C2 are third-party; C_IC is intercompany (VBUND = 'IC99', must be excluded)
    _write_csv(
        actuals / "KNA1/KNA1.csv",
        [
            {"KUNNR": "0000001001", "LAND1": "NL", "VBUND": "", "NAME1": "Test Customer A"},
            {"KUNNR": "0000001002", "LAND1": "GB", "VBUND": "", "NAME1": "Test Customer B"},
            {"KUNNR": "0000009999", "LAND1": "DE", "VBUND": "IC99", "NAME1": "Test Group Company"},
        ],
    )
    _write_csv(
        actuals / "KNB1/KNB1.csv",
        [
            {"BUKRS": co, "KUNNR": "0000001001", "ZTERM": "NT30"},
            {"BUKRS": co, "KUNNR": "0000001002", "ZTERM": "NT30"},
        ],
    )
    _write_csv(
        actuals / "T052/T052.csv",
        [
            {
                "ZTERM": "NT30", "ZTAGG": "00", "ZDART": "B", "ZFAEL": "00",
                "ZMONA": "00", "ZTAG1": "30", "ZTAG2": "00", "ZTAG3": "00",
                "ZSTG1": "00", "ZSMN1": "00",
            }
        ],
    )

    # Build 6 months of history (2025-10 .. 2026-03) so Layer A/B/C/Model F/U all have context + query
    bsad_rows = []
    bsid_rows = []
    bkpf_rows = []
    febko_rows = []
    febep_rows = []
    vbrk_rows = []
    vbrp_rows = []
    vbak_rows = []
    vbap_rows = []
    vbep_rows = []
    vbfa_rows = []
    vbkd_rows = []
    vbpa_rows = []
    likp_rows = []
    cdhdr_rows = []
    cdpos_rows = []

    months = [
        ("2025", "10", "20251010", "20251112", "2025"),
        ("2025", "11", "20251110", "20251212", "2025"),
        ("2025", "12", "20251210", "20260112", "2026"),
        ("2026", "01", "20260110", "20260212", "2026"),
        ("2026", "02", "20260210", "20260312", "2026"),
    ]

    for idx, (yr, mo, post_dt, pay_dt, pay_yr) in enumerate(months, start=1):
        inv_eur = f"10000000{idx:02d}"
        pay_eur = f"20000000{idx:02d}"
        bill_eur = f"90000000{idx:02d}"
        ord_eur = f"50000000{idx:02d}"

        # EUR invoice linked DIRECT to bank statement line
        bsad_rows.append(
            {
                "BUKRS": co, "KUNNR": "0000001001", "BELNR": inv_eur, "GJAHR": yr, "BUZEI": "001",
                "BLART": "RV", "BSCHL": "01", "SHKZG": "S", "WRBTR": "150000.00", "DMBTR": "150000.00",
                "WAERS": "EUR", "BUDAT": post_dt, "BLDAT": post_dt, "ZFBDT": post_dt,
                "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                "AUGBL": pay_eur, "AUGGJ": pay_yr, "AUGDT": pay_dt,
                "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "",
                "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": bill_eur,
            }
        )
        bkpf_rows.append(
            {
                "BUKRS": co, "BELNR": inv_eur, "GJAHR": yr, "BLART": "RV", "TCODE": "VF01",
                "USNAM": "BATCH", "BUDAT": post_dt, "CPUDT": post_dt, "STBLG": "", "STJAH": "",
                "AWKEY": bill_eur, "WAERS": "EUR", "KURSF": "1.00000",
            }
        )
        bkpf_rows.append(
            {
                "BUKRS": co, "BELNR": pay_eur, "GJAHR": pay_yr, "BLART": "DZ", "TCODE": "FF_5",
                "USNAM": "BANK_AUTO", "BUDAT": pay_dt, "CPUDT": pay_dt, "STBLG": "", "STJAH": "",
                "AWKEY": "", "WAERS": "EUR", "KURSF": "1.00000",
            }
        )
        kukey = f"K{idx:04d}"
        febko_rows.append(
            {"KUKEY": kukey, "BUKRS": co, "HBKID": "HB01", "HKTID": "EUR1", "AZDAT": pay_dt, "WAERS": "EUR"}
        )
        febep_rows.append(
            {
                "KUKEY": kukey, "ESNUM": "0001", "BELNR": pay_eur, "NBBLN": pay_eur, "GJAHR": pay_yr,
                "VALUT": pay_dt, "KWBTR": "150000.00", "KWAER": "EUR", "EPVOZ": "H", "VGINT": "AB01",
            }
        )
        # Also a G/L-only line with NBBLN='-' that MUST be excluded from bank actuals
        febep_rows.append(
            {
                "KUKEY": kukey, "ESNUM": "0002", "BELNR": "", "NBBLN": "-", "GJAHR": pay_yr,
                "VALUT": pay_dt, "KWBTR": "99999.00", "KWAER": "EUR", "EPVOZ": "H", "VGINT": "AB01",
            }
        )

        # VBRK + VBRP + SD Order for EUR invoice
        vbrk_rows.append({"VBELN": bill_eur, "VKORG": "SO01", "VTWEG": "10", "SPART": "00", "KUNAG": "0000001001"})
        vbrp_rows.append({"VBELN": bill_eur, "AUBEL": ord_eur, "AUPOS": "000010", "NETWR": "125000.00", "MWSBP": "25000.00"})
        ord_dt = (pd.Timestamp(post_dt) - pd.Timedelta(days=25)).strftime("%Y%m%d")
        vbak_rows.append(
            {
                "VBELN": ord_eur, "ERDAT": ord_dt, "VBTYP": "C", "AUART": "ORD1", "VKORG": "SO01",
                "KUNNR": "0000001001", "WAERK": "EUR", "VDATU": post_dt, "LIFSK": "", "FAKSK": "",
            }
        )
        vbap_rows.append(
            {
                "VBELN": ord_eur, "POSNR": "000010", "ABGRU": "", "KWMENG": "10",
                "NETWR": "125000.00", "MWSBP": "25000.00", "FAKSP": "", "ERDAT": ord_dt,
            }
        )
        vbep_rows.append(
            {"VBELN": ord_eur, "POSNR": "000010", "ETENR": "0001", "EDATU": post_dt, "WMENG": "10", "BMENG": "10", "LIFSP": ""}
        )
        vbkd_rows.append({"VBELN": ord_eur, "POSNR": "000000", "ZTERM": "NT30"})
        vbpa_rows.append({"VBELN": ord_eur, "POSNR": "000000", "PARVW": "RG", "KUNNR": "0000001001"})
        vbfa_rows.append(
            {"VBELV": ord_eur, "POSNV": "000010", "VBELN": bill_eur, "VBTYP_V": "C", "VBTYP_N": "M", "RFMNG": "10", "ERDAT": post_dt}
        )

        # GBP invoice linked INDIRECT (bank posting on-account -> cleared later)
        inv_gbp = f"11000000{idx:02d}"
        onacc_gbp = f"21000000{idx:02d}"
        clr_gbp = f"31000000{idx:02d}"
        bill_gbp = f"91000000{idx:02d}"
        bsad_rows.extend(
            [
                {
                    "BUKRS": co, "KUNNR": "0000001002", "BELNR": inv_gbp, "GJAHR": yr, "BUZEI": "001",
                    "BLART": "RV", "BSCHL": "01", "SHKZG": "S", "WRBTR": "100000.00", "DMBTR": "118000.00",
                    "WAERS": "GBP", "BUDAT": post_dt, "BLDAT": post_dt, "ZFBDT": post_dt,
                    "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                    "AUGBL": clr_gbp, "AUGGJ": pay_yr, "AUGDT": pay_dt,
                    "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "",
                    "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": bill_gbp,
                },
                {
                    "BUKRS": co, "KUNNR": "0000001002", "BELNR": onacc_gbp, "GJAHR": pay_yr, "BUZEI": "001",
                    "BLART": "DZ", "BSCHL": "15", "SHKZG": "H", "WRBTR": "100000.00", "DMBTR": "118000.00",
                    "WAERS": "GBP", "BUDAT": pay_dt, "BLDAT": pay_dt, "ZFBDT": pay_dt,
                    "ZBD1T": "0", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "",
                    "AUGBL": clr_gbp, "AUGGJ": pay_yr, "AUGDT": pay_dt,
                    "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "",
                    "HKONT": "121000", "GKART": "S", "GHKON": "113100", "ZUONR": "", "XBLNR": "",
                },
            ]
        )
        bkpf_rows.extend(
            [
                {
                    "BUKRS": co, "BELNR": inv_gbp, "GJAHR": yr, "BLART": "RV", "TCODE": "VF01",
                    "USNAM": "BATCH", "BUDAT": post_dt, "CPUDT": post_dt, "STBLG": "", "STJAH": "",
                    "AWKEY": bill_gbp, "WAERS": "GBP", "KURSF": "1.18000",
                },
                {
                    "BUKRS": co, "BELNR": onacc_gbp, "GJAHR": pay_yr, "BLART": "DZ", "TCODE": "FF_5",
                    "USNAM": "BANK_AUTO", "BUDAT": pay_dt, "CPUDT": pay_dt, "STBLG": "", "STJAH": "",
                    "AWKEY": "", "WAERS": "GBP", "KURSF": "1.18000",
                },
                {
                    "BUKRS": co, "BELNR": clr_gbp, "GJAHR": pay_yr, "BLART": "AB", "TCODE": "FB05",
                    "USNAM": "CASH_APP", "BUDAT": pay_dt, "CPUDT": pay_dt, "STBLG": "", "STJAH": "",
                    "AWKEY": "", "WAERS": "GBP", "KURSF": "1.18000",
                },
            ]
        )
        kukey_g = f"G{idx:04d}"
        febko_rows.append(
            {"KUKEY": kukey_g, "BUKRS": co, "HBKID": "HB02", "HKTID": "GBP1", "AZDAT": pay_dt, "WAERS": "GBP"}
        )
        febep_rows.append(
            {
                "KUKEY": kukey_g, "ESNUM": "0001", "BELNR": onacc_gbp, "NBBLN": onacc_gbp, "GJAHR": pay_yr,
                "VALUT": pay_dt, "KWBTR": "100000.00", "KWAER": "GBP", "EPVOZ": "H", "VGINT": "AB01",
            }
        )
        vbrk_rows.append({"VBELN": bill_gbp, "VKORG": "SO02", "VTWEG": "10", "SPART": "00", "KUNAG": "0000001002"})

    # Add 1-hop CHAIN reposted invoice + credit note + reversed invoice + intercompany invoice
    # (a) Reposted invoice (1200000001) -> ZV reposting (4000000001) -> bank payment (4100000001)
    bsad_rows.extend(
        [
            {
                "BUKRS": co, "KUNNR": "0000001001", "BELNR": "1200000001", "GJAHR": "2026", "BUZEI": "001",
                "BLART": "RV", "BSCHL": "01", "SHKZG": "S", "WRBTR": "50000.00", "DMBTR": "50000.00",
                "WAERS": "EUR", "BUDAT": "20260115", "BLDAT": "20260115", "ZFBDT": "20260115",
                "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                "AUGBL": "4000000001", "AUGGJ": "2026", "AUGDT": "20260120",
                "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "",
                "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": "",
            },
            {
                "BUKRS": co, "KUNNR": "0000001001", "BELNR": "4000000001", "GJAHR": "2026", "BUZEI": "001",
                "BLART": "ZV", "BSCHL": "06", "SHKZG": "S", "WRBTR": "50000.00", "DMBTR": "50000.00",
                "WAERS": "EUR", "BUDAT": "20260120", "BLDAT": "20260120", "ZFBDT": "20260120",
                "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                "AUGBL": "4100000001", "AUGGJ": "2026", "AUGDT": "20260215",
                "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "",
                "HKONT": "121000", "GKART": "S", "GHKON": "121000", "ZUONR": "", "XBLNR": "",
            },
            # (b) Credit note (DG) referencing invoice 1000000004 (EUR, 2026-01)
            {
                "BUKRS": co, "KUNNR": "0000001001", "BELNR": "1300000001", "GJAHR": "2026", "BUZEI": "001",
                "BLART": "DG", "BSCHL": "11", "SHKZG": "H", "WRBTR": "5000.00", "DMBTR": "5000.00",
                "WAERS": "EUR", "BUDAT": "20260118", "BLDAT": "20260118", "ZFBDT": "20260118",
                "ZBD1T": "0", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "",
                "AUGBL": "2000000004", "AUGGJ": "2026", "AUGDT": "20260212",
                "REBZG": "1000000004", "REBZJ": "2026", "REBZZ": "001", "VBUND": "",
                "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": "",
            },
            # (c) Reversed invoice (1400000001)
            {
                "BUKRS": co, "KUNNR": "0000001001", "BELNR": "1400000001", "GJAHR": "2026", "BUZEI": "001",
                "BLART": "RV", "BSCHL": "01", "SHKZG": "S", "WRBTR": "10000.00", "DMBTR": "10000.00",
                "WAERS": "EUR", "BUDAT": "20260112", "BLDAT": "20260112", "ZFBDT": "20260112",
                "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                "AUGBL": "1400000002", "AUGGJ": "2026", "AUGDT": "20260114",
                "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "",
                "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": "",
            },
            # (d) Intercompany invoice (must be dropped by VBUND filter)
            {
                "BUKRS": co, "KUNNR": "0000009999", "BELNR": "1500000001", "GJAHR": "2026", "BUZEI": "001",
                "BLART": "RV", "BSCHL": "01", "SHKZG": "S", "WRBTR": "999999.00", "DMBTR": "999999.00",
                "WAERS": "EUR", "BUDAT": "20260112", "BLDAT": "20260112", "ZFBDT": "20260112",
                "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                "AUGBL": "", "AUGGJ": "", "AUGDT": "",
                "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "IC99",
                "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": "",
            },
        ]
    )
    bkpf_rows.extend(
        [
            {
                "BUKRS": co, "BELNR": "1200000001", "GJAHR": "2026", "BLART": "RV", "TCODE": "VF01",
                "USNAM": "BATCH", "BUDAT": "20260115", "CPUDT": "20260115", "STBLG": "", "STJAH": "",
                "AWKEY": "", "WAERS": "EUR", "KURSF": "1.00000",
            },
            {
                "BUKRS": co, "BELNR": "4000000001", "GJAHR": "2026", "BLART": "ZV", "TCODE": "FB05",
                "USNAM": "BATCH", "BUDAT": "20260120", "CPUDT": "20260120", "STBLG": "", "STJAH": "",
                "AWKEY": "", "WAERS": "EUR", "KURSF": "1.00000",
            },
            {
                "BUKRS": co, "BELNR": "4100000001", "GJAHR": "2026", "BLART": "DZ", "TCODE": "FF_5",
                "USNAM": "BANK_AUTO", "BUDAT": "20260215", "CPUDT": "20260215", "STBLG": "", "STJAH": "",
                "AWKEY": "", "WAERS": "EUR", "KURSF": "1.00000",
            },
            {
                "BUKRS": co, "BELNR": "1300000001", "GJAHR": "2026", "BLART": "DG", "TCODE": "VF01",
                "USNAM": "BATCH", "BUDAT": "20260118", "CPUDT": "20260118", "STBLG": "", "STJAH": "",
                "AWKEY": "", "WAERS": "EUR", "KURSF": "1.00000",
            },
            {
                "BUKRS": co, "BELNR": "1400000001", "GJAHR": "2026", "BLART": "RV", "TCODE": "VF01",
                "USNAM": "BATCH", "BUDAT": "20260112", "CPUDT": "20260112", "STBLG": "1400000002", "STJAH": "2026",
                "AWKEY": "", "WAERS": "EUR", "KURSF": "1.00000",
            },
            {
                "BUKRS": co, "BELNR": "1400000002", "GJAHR": "2026", "BLART": "RV", "TCODE": "VF11",
                "USNAM": "BATCH", "BUDAT": "20260114", "CPUDT": "20260114", "STBLG": "", "STJAH": "",
                "AWKEY": "", "WAERS": "EUR", "KURSF": "1.00000",
            },
        ]
    )
    febko_rows.append({"KUKEY": "K9001", "BUKRS": co, "HBKID": "HB01", "HKTID": "EUR1", "AZDAT": "20260215", "WAERS": "EUR"})
    febep_rows.append(
        {
            "KUKEY": "K9001", "ESNUM": "0001", "BELNR": "4100000001", "NBBLN": "4100000001", "GJAHR": "2026",
            "VALUT": "20260215", "KWBTR": "50000.00", "KWAER": "EUR", "EPVOZ": "H", "VGINT": "AB01",
        }
    )

    # Open AR invoices in BSID (2026-03, plus a residual item chained via REBZG)
    bsid_rows.extend(
        [
            {
                "BUKRS": co, "KUNNR": "0000001001", "BELNR": "1000000090", "GJAHR": "2026", "BUZEI": "001",
                "BLART": "RV", "BSCHL": "01", "SHKZG": "S", "WRBTR": "180000.00", "DMBTR": "180000.00",
                "WAERS": "EUR", "BUDAT": "20260310", "BLDAT": "20260310", "ZFBDT": "20260310",
                "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                "AUGBL": "", "AUGGJ": "", "AUGDT": "",
                "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "",
                "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": "9000000090",
            },
            {
                "BUKRS": co, "KUNNR": "0000001002", "BELNR": "1100000090", "GJAHR": "2026", "BUZEI": "001",
                "BLART": "RV", "BSCHL": "01", "SHKZG": "S", "WRBTR": "120000.00", "DMBTR": "141600.00",
                "WAERS": "GBP", "BUDAT": "20260312", "BLDAT": "20260312", "ZFBDT": "20260312",
                "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                "AUGBL": "", "AUGGJ": "", "AUGDT": "",
                "REBZG": "", "REBZJ": "", "REBZZ": "", "VBUND": "",
                "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": "9100000090",
            },
            # Residual item pointing to 1000000090 via REBZG
            {
                "BUKRS": co, "KUNNR": "0000001001", "BELNR": "1000000091", "GJAHR": "2026", "BUZEI": "001",
                "BLART": "DZ", "BSCHL": "06", "SHKZG": "S", "WRBTR": "20000.00", "DMBTR": "20000.00",
                "WAERS": "EUR", "BUDAT": "20260320", "BLDAT": "20260320", "ZFBDT": "20260310",
                "ZBD1T": "30", "ZBD2T": "0", "ZBD3T": "0", "ZTERM": "NT30",
                "AUGBL": "", "AUGGJ": "", "AUGDT": "",
                "REBZG": "1000000090", "REBZJ": "2026", "REBZZ": "001", "VBUND": "",
                "HKONT": "121000", "GKART": "S", "GHKON": "400000", "ZUONR": "", "XBLNR": "",
            },
        ]
    )
    bkpf_rows.extend(
        [
            {
                "BUKRS": co, "BELNR": "1000000090", "GJAHR": "2026", "BLART": "RV", "TCODE": "VF01",
                "USNAM": "BATCH", "BUDAT": "20260310", "CPUDT": "20260310", "STBLG": "", "STJAH": "",
                "AWKEY": "9000000090", "WAERS": "EUR", "KURSF": "1.00000",
            },
            {
                "BUKRS": co, "BELNR": "1100000090", "GJAHR": "2026", "BLART": "RV", "TCODE": "VF01",
                "USNAM": "BATCH", "BUDAT": "20260312", "CPUDT": "20260312", "STBLG": "", "STJAH": "",
                "AWKEY": "9100000090", "WAERS": "GBP", "KURSF": "1.18000",
            },
            {
                "BUKRS": co, "BELNR": "1000000091", "GJAHR": "2026", "BLART": "DZ", "TCODE": "FB05",
                "USNAM": "CASH_APP", "BUDAT": "20260320", "CPUDT": "20260320", "STBLG": "", "STJAH": "",
                "AWKEY": "", "WAERS": "EUR", "KURSF": "1.00000",
            },
        ]
    )
    vbrk_rows.extend(
        [
            {"VBELN": "9000000090", "VKORG": "SO01", "VTWEG": "10", "SPART": "00", "KUNAG": "0000001001"},
            {"VBELN": "9100000090", "VKORG": "SO02", "VTWEG": "10", "SPART": "00", "KUNAG": "0000001002"},
        ]
    )

    # Open SD orders at 2026-03-24 + CDPOS rollback test order:
    # Order 5000000090: currently open for 2026-04 delivery (DELIVERED_NOT_INVOICED via LIKP)
    # Order 5000000091: created 2026-01-05, currently ABGRU='Z1' (rejected on 2026-02-05 in CDPOS!)
    #   -> MUST appear in 2026-01-24 snapshot and NOT in 2026-02-24 / 2026-03-24 snapshots.
    vbak_rows.extend(
        [
            {
                "VBELN": "5000000090", "ERDAT": "20260301", "VBTYP": "C", "AUART": "ORD1", "VKORG": "SO01",
                "KUNNR": "0000001001", "WAERK": "EUR", "VDATU": "20260415", "LIFSK": "", "FAKSK": "",
            },
            {
                "VBELN": "5000000091", "ERDAT": "20260105", "VBTYP": "C", "AUART": "ORD1", "VKORG": "SO01",
                "KUNNR": "0000001001", "WAERK": "EUR", "VDATU": "20260220", "LIFSK": "", "FAKSK": "",
            },
            {
                "VBELN": "5000000092", "ERDAT": "20260305", "VBTYP": "C", "AUART": "ORD2", "VKORG": "SO02",
                "KUNNR": "0000001002", "WAERK": "GBP", "VDATU": "20260420", "LIFSK": "", "FAKSK": "",
            },
        ]
    )
    vbap_rows.extend(
        [
            {
                "VBELN": "5000000090", "POSNR": "000010", "ABGRU": "", "KWMENG": "10",
                "NETWR": "140000.00", "MWSBP": "0.00", "FAKSP": "", "ERDAT": "20260301",
            },
            {
                "VBELN": "5000000091", "POSNR": "000010", "ABGRU": "Z1", "KWMENG": "5",
                "NETWR": "75000.00", "MWSBP": "0.00", "FAKSP": "", "ERDAT": "20260105",
            },
            {
                "VBELN": "5000000092", "POSNR": "000010", "ABGRU": "", "KWMENG": "8",
                "NETWR": "90000.00", "MWSBP": "0.00", "FAKSP": "", "ERDAT": "20260305",
            },
        ]
    )
    vbep_rows.extend(
        [
            {"VBELN": "5000000090", "POSNR": "000010", "ETENR": "0001", "EDATU": "20260415", "WMENG": "10", "BMENG": "10", "LIFSP": ""},
            {"VBELN": "5000000091", "POSNR": "000010", "ETENR": "0001", "EDATU": "20260220", "WMENG": "5", "BMENG": "5", "LIFSP": ""},
            {"VBELN": "5000000092", "POSNR": "000010", "ETENR": "0001", "EDATU": "20260420", "WMENG": "8", "BMENG": "8", "LIFSP": ""},
        ]
    )
    vbkd_rows.extend(
        [
            {"VBELN": "5000000090", "POSNR": "000000", "ZTERM": "NT30"},
            {"VBELN": "5000000091", "POSNR": "000000", "ZTERM": "NT30"},
            {"VBELN": "5000000092", "POSNR": "000000", "ZTERM": "NT30"},
        ]
    )
    vbpa_rows.extend(
        [
            {"VBELN": "5000000090", "POSNR": "000000", "PARVW": "RG", "KUNNR": "0000001001"},
            {"VBELN": "5000000091", "POSNR": "000000", "PARVW": "RG", "KUNNR": "0000001001"},
            {"VBELN": "5000000092", "POSNR": "000000", "PARVW": "RG", "KUNNR": "0000001002"},
        ]
    )
    vbfa_rows.append(
        {"VBELV": "5000000090", "POSNV": "000010", "VBELN": "8000000090", "VBTYP_V": "C", "VBTYP_N": "J", "RFMNG": "10", "ERDAT": "20260320"}
    )
    likp_rows.append({"VBELN": "8000000090", "WADAT_IST": "20260320"})
    cdhdr_rows.append({"OBJECTID": "5000000091", "CHANGENR": "0000000100", "UDATE": "20260205", "UTIME": "120000"})
    cdpos_rows.append(
        {
            "OBJECTID": "5000000091", "CHANGENR": "0000000100", "TABNAME": "VBAP",
            "TABKEY": "1005000000091000010", "FNAME": "ABGRU", "CHNGIND": "U",
            "VALUE_OLD": "", "VALUE_NEW": "Z1",
        }
    )

    _write_csv(actuals / "BSAD/BSAD.csv", bsad_rows)
    _write_csv(actuals / "BSID/BSID.csv", bsid_rows)
    _write_csv(actuals / "BKPF/BKPF.csv", bkpf_rows)
    _write_csv(actuals / "FEBKO/FEBKO.csv", febko_rows)
    _write_csv(actuals / "FEBEP/FEBEP.csv", febep_rows)
    _write_csv(actuals / "VBRK/VBRK.csv", vbrk_rows)
    _write_csv(actuals / "VBRP/VBRP.csv", vbrp_rows)
    _write_csv(actuals / "VBAK/VBAK.csv", vbak_rows)
    _write_csv(actuals / "VBAP/VBAP.csv", vbap_rows)
    _write_csv(actuals / "VBEP/VBEP.csv", vbep_rows)
    _write_csv(actuals / "VBFA/VBFA.csv", vbfa_rows)
    _write_csv(actuals / "VBKD/VBKD.csv", vbkd_rows)
    _write_csv(actuals / "VBPA/VBPA.csv", vbpa_rows)
    _write_csv(actuals / "LIKP/LIKP.csv", likp_rows)
    _write_csv(actuals / "CDHDR/CDHDR.csv", cdhdr_rows)
    _write_csv(actuals / "CDPOS/CDPOS.csv", cdpos_rows)

    # FX tables (TCURR / TCURF / TCURV) using SAP inverted date GDATU = 99999999 - YYYYMMDD
    # 2025-01-01 -> 99999999 - 20250101 = 79749898
    _write_csv(
        fx_dir / "TCURV/TCURV.csv",
        [{"KURST": "M", "XINVR": "X"}],
    )
    _write_csv(
        fx_dir / "TCURF/TCURF.csv",
        [{"KURST": "M", "FCURR": "GBP", "TCURR": "EUR", "GDATU": "79749898", "FFACT": "1", "TFACT": "1", "ABWCT": "", "ABWGA": "00000000"}],
    )
    _write_csv(
        fx_dir / "TCURR/TCURR.csv",
        [{"KURST": "M", "FCURR": "GBP", "TCURR": "EUR", "GDATU": "79749898", "UKURS": "1.18000"}],
    )

    # SAP BW Dynamic List Display (pipe-delimited 2-line wrapped) demand plan export
    forecast_dir.mkdir(parents=True, exist_ok=True)
    bw_lines = [
        "SAP BW Export",
        "|ROFO / AOP Version|Calendar Day|Company code|Sales Organization|Plant|Customer Planning Gr|Material|",
        "|Distribution Channel|Division|InfoProviders|Quantity|Period Value LC|Local Curr|Timestamp|",
        "|------------------|------------|------------|------------------|-----|--------------------|--------|",
    ]
    plan_months = [
        ("15.10.2025", "180,000.00"),
        ("15.11.2025", "185,000.00"),
        ("15.12.2025", "190,000.00"),
        ("15.01.2026", "195,000.00"),
        ("15.02.2026", "200,000.00"),
        ("15.03.2026", "205,000.00"),
        ("15.04.2026", "210,000.00"),
        ("15.05.2026", "215,000.00"),
        ("15.06.2026", "220,000.00"),
        ("15.07.2026", "225,000.00"),
    ]
    for cal_day, val_str in plan_months:
        for sorg in ("S4_SO01", "S4_SO02"):
            bw_lines.append(f"|900|{cal_day}|S4_{co}|{sorg}|S4_P01|S4_PG1|S4_MAT1|")
            bw_lines.append(f"|S4_10|S4_00|ZDP_PROV|100|{val_str}|EUR|20250925080000|")
    # Include a negative adjustment row with SAP trailing minus to verify parse_sap_amount
    bw_lines.append(f"|900|15.04.2026|S4_{co}|S4_SO01|S4_P01|S4_PG1|S4_MAT1|")
    bw_lines.append("|S4_10|S4_00|ZDP_PROV|10-|10,000.00-|EUR|20250925080000|")
    (forecast_dir / "demand_plan_bw.txt").write_text("\n".join(bw_lines) + "\n", encoding="latin-1")

    # Cycle calendar CSV
    _write_csv(
        calendar_csv,
        [
            {"COMPANY_CODE": co, "ORIGIN_CYCLE": "2025-10", "CUTOFF_DATE": "2025-10-24", "DOWNLOAD_DATE": "2025-10-25", "CUTOFF_MODE": "cut"},
            {"COMPANY_CODE": co, "ORIGIN_CYCLE": "2025-11", "CUTOFF_DATE": "2025-11-24", "DOWNLOAD_DATE": "2025-11-25", "CUTOFF_MODE": "cut"},
            {"COMPANY_CODE": co, "ORIGIN_CYCLE": "2025-12", "CUTOFF_DATE": "2025-12-24", "DOWNLOAD_DATE": "2025-12-25", "CUTOFF_MODE": "cut"},
            {"COMPANY_CODE": co, "ORIGIN_CYCLE": "2026-01", "CUTOFF_DATE": "2026-01-24", "DOWNLOAD_DATE": "2026-01-25", "CUTOFF_MODE": "cut"},
            {"COMPANY_CODE": co, "ORIGIN_CYCLE": "2026-02", "CUTOFF_DATE": "2026-02-24", "DOWNLOAD_DATE": "2026-02-25", "CUTOFF_MODE": "cut"},
            {"COMPANY_CODE": co, "ORIGIN_CYCLE": "2026-03", "CUTOFF_DATE": "2026-03-24", "DOWNLOAD_DATE": "2026-03-25", "CUTOFF_MODE": "cut"},
        ],
    )
    return {
        "actuals": actuals,
        "forecast": forecast_dir,
        "fx": fx_dir,
        "calendar": calendar_csv,
    }


class _StubRptClient:
    """Deterministic SAP-RPT-1.6 stub for offline end-to-end testing."""

    def __init__(self, *args, **kwargs):
        self.calls = 0
        self.stats = {"api_calls": 0, "cache_hits": 0}

    def is_configured(self) -> bool:
        return True

    def regress_frame(self, ctx, qry, features, target_col, *, batch_rows=500, use_cache=True):
        self.calls += 1
        self.stats["api_calls"] += 1
        n = len(qry)
        return pd.DataFrame(
            {"PRED": [0.45] * n, "LOW": [0.25] * n, "HIGH": [0.65] * n},
            index=qry.index,
        )


def test_empty_db_raw_extracts_to_dp_to_forecast_end_to_end(tmp_path, monkeypatch):
    """Starting from a completely empty DB + raw extracts, populate all 10 ARCF_DP_* + FX and run RPT forecast."""
    db_path = tmp_path / "empty_e2e.db"
    # get_engine() only redirects to SQLite through TEST_DATABASE_URL; any other name reaches the real HANA.
    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("COMPANY_CODE", "DEMO")
    reset_engine()
    reset_schema_ready()
    # Stop before any write if the isolation is ever lost (the ETL below deletes and rewrites tables).
    assert is_sqlite_engine(get_engine()), "This test must never run against HANA"

    paths = _create_synthetic_raw_extracts(tmp_path / "raw_data", co="DEMO")
    cfg = EtlConfig(
        company_code="DEMO",
        period_start="2025-10-01",
        local_ccy="EUR",
        cutoff_mode="cut",
        order_types=("ORD1", "ORD2"),
        demand_plan_providers=("ZDP_PROV",),
        demand_plan_key_prefix="S4_",
        fx_start="2025-10",
        strict=True,
        progress=False,
    )

    counts = run_build_data_products(
        cfg,
        extract_dir=paths["actuals"],
        forecast_dir=paths["forecast"],
        fx_dir=paths["fx"],
        calendar_csv=paths["calendar"],
        replace=True,
    )

    # 1. Every single one of the 10 ARCF_DP_* tables + ARCF_FX_RATE_MONTHLY is populated
    readiness = check_dp_readiness("DEMO")
    for tbl in DP_TABLE_NAMES:
        assert readiness[tbl] > 0, f"Expected {tbl} to be populated from scratch, got 0"
        assert counts[tbl] == readiness[tbl]
    assert counts["ARCF_FX_RATE_MONTHLY"] > 0

    # The load is recorded step by step, with the last day that documents and bank statements cover.
    log = fetch_load_log("DEMO").set_index("STEP")
    assert set(log.index) == {"fi", "customers", "sd", "plan", "fx"} and set(log["STATUS"]) == {"COMPLETED"} and log["LOAD_ID"].nunique() == 1

    # Customer names for display: only the customers KNB1 lists for the company code (not the group company).
    assert counts["ARCF_DP_CUSTOMER_MASTER"] == 2
    from app.db.repository import get_customer_names

    assert get_customer_names("DEMO", ["0000001001", "0000001002", "0000009999"]) == {
        "0000001001": "Test Customer A",
        "0000001002": "Test Customer B",
    }
    assert fetch_data_until("DEMO") is not None and {c["name"] for c in json.loads(log.loc["fi", "CONTROLS"])} >= {"cash vs bank", "link fields"}

    # 2. Verify domain rules inside each Data Product
    inv = fetch_dp_invoices("DEMO")
    assert "0000009999" not in set(inv["KUNNR"]), "Intercompany customer (VBUND) must be excluded"
    assert set(inv["ITEM_ROLE"]) == {"ROOT", "RESIDUAL"}
    assert "SO01" in set(inv["SALES_ORG"]) and "SO02" in set(inv["SALES_ORG"])

    ev = fetch_dp_payment_events("DEMO")
    assert {"DIRECT", "INDIRECT", "CHAIN", "REVERSAL"} <= set(ev["LABEL_SOURCE"])
    assert "REVERSED" in set(ev["EVENT_TYPE"])

    cr = fetch_dp_credit_allocations("DEMO")
    assert len(cr) == 1
    assert float(cr["CREDIT_AMOUNT_DC"].iloc[0]) == pytest.approx(5000.0)

    # CDPOS rollback check: order 5000000091 rejected on 2026-02-05 -> open on 2026-01-24, absent on 2026-02-24
    snaps = fetch_dp_open_order_snapshots("DEMO")
    snaps_jan = snaps[snaps["ORIGIN"] == pd.Timestamp("2026-01-24")]
    snaps_feb = snaps[snaps["ORIGIN"] == pd.Timestamp("2026-02-24")]
    snaps_mar = snaps[snaps["ORIGIN"] == pd.Timestamp("2026-03-24")]
    assert "5000000091" in set(snaps_jan["VBELN"]), "CDPOS rollback should restore order 5000000091 at 2026-01-24"
    assert "5000000091" not in set(snaps_feb["VBELN"]), "Rejected order 5000000091 must be excluded at 2026-02-24"
    assert "5000000090" in set(snaps_mar["VBELN"])
    assert bool(snaps_mar.loc[snaps_mar["VBELN"] == "5000000090", "IS_DELIVERED"].iloc[0]) is True
    assert snaps["DELIVERED_SHARE"].between(0.0, 1.0).all() and snaps["CONFIRMED_SHARE"].between(0.0, 1.0).all()
    assert float(snaps_mar.loc[snaps_mar["VBELN"] == "5000000090", "DELIVERED_SHARE"].iloc[0]) > 0.0

    links = fetch_dp_invoice_order_links("DEMO")
    assert len(links) >= 5
    assert float(links["ALLOC_SHARE"].iloc[0]) == pytest.approx(1.0)

    plan = fetch_dp_demand_plan("DEMO")
    assert set(plan["SALES_ORG"]) == {"SO01", "SO02"}
    # 2026-04 SO01 = 210,000 - 10,000 (trailing minus) = 200,000
    apr_so01 = plan[(plan["TARGET_MONTH"] == "2026-04") & (plan["SALES_ORG"] == "SO01")]["PLAN_EUR"].iloc[0]
    assert float(apr_so01) == pytest.approx(200_000.0)

    # Verify both FX sources (SAP_RATE_TABLE and DOCUMENT_RATE) and excluded G/L bank line
    engine = get_engine()
    with engine.connect() as conn:
        fx_sources = {
            r[0]
            for r in conn.execute(
                text('SELECT DISTINCT "SOURCE" FROM "ARCF_FX_RATE_MONTHLY" WHERE "COMPANY_CODE" = :co'),
                {"co": "DEMO"},
            ).fetchall()
        }
        assert fx_sources == {"SAP_RATE_TABLE", "DOCUMENT_RATE"}
        bank_nov = conn.execute(
            text(
                'SELECT "ACTUAL_BANK_DC" FROM "ARCF_DP_BANK_ACTUALS_MONTHLY" '
                'WHERE "COMPANY_CODE" = :co AND "VALUE_MONTH" = \'2025-11\' AND "CURRENCY" = \'EUR\''
            ),
            {"co": "DEMO"},
        ).scalar()
        assert float(bank_nov) == pytest.approx(150_000.0), "G/L-only line with NBBLN='-' must be excluded"

    # 3. Run the real multi-horizon SAP-RPT-1.6 forecast engine directly on the newly built DP tables!
    ensure_hana_ready()  # the ETL only creates its own tables
    with engine.begin() as conn:
        conn.execute(
            text(
                'INSERT INTO "ARCF_COMPANY_CONFIG" ("COMPANY_CODE", "BUSINESS_GROUP", "LOCAL_CURRENCY", "HEDGED_CURRENCIES") '
                "VALUES ('DEMO', 'BG01', 'EUR', 'CHF,GBP,USD')"
            )
        )
    stub_client = _StubRptClient()
    result = run_forecast_cycle(
        origin_cycle="2026-03",
        company_code="DEMO",
        variant="PLAN_ORG",
        band_method="rms_student_t",
        with_unlinked=True,
        actor_user="e2e-test",
        rpt_client=stub_client,
    )
    assert result["origin_cycle"] == "2026-03"
    assert result["lines_count"] > 0
    assert stub_client.calls > 0

    with engine.connect() as conn:
        for app_tbl in ("ARCF_FORECAST_RUNS", "ARCF_FORECAST_LINES", "ARCF_ORG_DETAIL", "ARCF_DRILLDOWN_ITEMS", "ARCF_SUBMISSIONS"):
            n = conn.execute(text(f'SELECT COUNT(*) FROM "{app_tbl}"')).scalar()
            assert int(n or 0) > 0, f"Expected {app_tbl} to be populated after run_forecast_cycle"

    reset_engine()
    reset_schema_ready()


def _white_label_terms() -> list:
    """Names that must not appear in the code, from the optional ``WHITE_LABEL_TERMS`` env var.

    The names are comma-separated (for example ``WHITE_LABEL_TERMS="name1,name2"``) and kept out of
    the repository on purpose: writing them in the test would leak them. Empty when unset.
    """
    raw = os.environ.get("WHITE_LABEL_TERMS", "")
    return [term.strip().lower() for term in raw.split(",") if term.strip()]


def test_bdc_etl_reference_is_standalone_and_white_labeled():
    """Ensure bdc_etl_reference/ has no demo_predictions imports and none of the WHITE_LABEL_TERMS names."""
    etl_dir = REPO_ROOT / "bdc_etl_reference"
    banned = _white_label_terms()
    for py_file in sorted(etl_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        for term in banned:
            assert term not in src.lower(), f"White-label term leaked into {py_file}"
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("demo_predictions"), f"Forbidden import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("demo_predictions"), f"Forbidden import in {py_file}"
