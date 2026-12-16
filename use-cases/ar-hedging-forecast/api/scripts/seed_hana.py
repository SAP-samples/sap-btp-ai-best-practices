"""Idempotent HANA/SQLite seeder for canonical ``ARCF_DP_*`` Data Products and ``ARCF_*`` tables.

Loads the self-contained sample bundle from ``api/sample_data/`` (with zero dependency on
external research folders or raw 11 GB ERP extracts):
1. ``ARCF_FX_RATE_MONTHLY`` (monthly exchange rates).
2. The 10 core modeling ``ARCF_DP_*`` ERP-fact Data Product tables plus ``ARCF_DP_LOAD_LOG``
   (simulating what SAP BDC / Datasphere / Databricks delivers in production so the real
   SAP-RPT-1.6 pipeline runs end-to-end out of the box).
3. Pre-seeded historical and active ``ARCF_*`` Workbench cycles so the UI boots immediately.

Usage (from repository root):
    PYTHONPATH=api python3 api/scripts/seed_hana.py [--replace] [--bundle-dir api/sample_data]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
API_DIR = REPO_ROOT / "api"
DEFAULT_BUNDLE_DIR = API_DIR / "sample_data"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.db.connection import get_engine  # noqa: E402
from app.db.repository import _bool_param, _ts_param, new_id, write_audit_event  # noqa: E402
from app.db.schema import DP_TABLE_NAMES, TABLE_SPECS, ensure_schema  # noqa: E402

DEFAULT_ACTIVE_CYCLE = "2026-08"

# Table -> (bundle file name, boolean columns, timestamp columns defaulted to now when omitted)
BUNDLE_LOAD_ORDER: Tuple[Tuple[str, str, Tuple[str, ...], Tuple[str, ...]], ...] = (
    ("ARCF_FX_RATE_MONTHLY", "fx_rate_monthly.csv.gz", (), ()),
    ("ARCF_DP_INVOICE", "dp_invoice.csv.gz", ("IS_REVERSED", "IN_WINDOW"), ()),
    ("ARCF_DP_PAYMENT_EVENT", "dp_payment_event.csv.gz", (), ()),
    ("ARCF_DP_CREDIT_ALLOCATION", "dp_credit_allocation.csv.gz", (), ()),
    ("ARCF_DP_OPEN_ORDER_SNAPSHOT", "dp_open_order_snapshot.csv.gz", ("IS_DELIVERED", "IS_CONFIRMED"), ()),
    ("ARCF_DP_INVOICE_ORDER_LINK", "dp_invoice_order_link.csv.gz", (), ()),
    ("ARCF_DP_DEMAND_PLAN", "dp_demand_plan.csv.gz", (), ()),
    ("ARCF_DP_BANK_ACTUALS_MONTHLY", "dp_bank_actuals_monthly.csv.gz", (), ()),
    ("ARCF_DP_CUSTOMER_TERMS", "dp_customer_terms.csv.gz", (), ()),
    ("ARCF_DP_PAYMENT_TERMS", "dp_payment_terms.csv.gz", (), ()),
    ("ARCF_DP_CYCLE_CALENDAR", "dp_cycle_calendar.csv.gz", (), ()),
    ("ARCF_DP_LOAD_LOG", "dp_load_log.csv.gz", (), ()),
    ("ARCF_COMPANY_CONFIG", "arcf_company_config.csv.gz", (), ()),
    ("ARCF_BASELINE_EXPOSURE", "arcf_baseline_exposure.csv.gz", (), ()),
    ("ARCF_FORECAST_RUNS", "arcf_runs.csv.gz", ("WITH_UNLINKED", "IS_LATEST"), ("CREATED_AT",)),
    ("ARCF_FORECAST_LINES", "arcf_lines.csv.gz", ("IS_HEDGED_FX",), ()),
    ("ARCF_SUBMISSIONS", "arcf_submissions.csv.gz", ("IS_CURRENT",), ("UPDATED_AT",)),
    ("ARCF_SUBMISSION_LINES", "arcf_submission_lines.csv.gz", ("IS_EDITED",), ()),
    ("ARCF_ORG_DETAIL", "arcf_org_detail.csv.gz", (), ()),
    ("ARCF_DRILLDOWN_ITEMS", "arcf_drilldown_items.csv.gz", (), ()),
    ("ARCF_BANK_EVIDENCE", "arcf_bank_evidence.csv.gz", ("INCLUDED_IN_ACTUALS",), ()),
)

CLEAR_ORDER: Tuple[str, ...] = (
    "ARCF_APPROVALS",
    "ARCF_NOTIFICATION_READS",
    "ARCF_NOTIFICATIONS",
    "ARCF_SUBMISSION_LINES",
    "ARCF_SUBMISSIONS",
    "ARCF_FORECAST_LINES",
    "ARCF_FORECAST_SEGMENT_BANDS",
    "ARCF_AI_GUIDANCE",
    "ARCF_FORECAST_RUNS",
    "ARCF_ORG_DETAIL",
    "ARCF_BASELINE_EXPOSURE",
    "ARCF_COMPANY_CONFIG",
    "ARCF_DP_LOAD_LOG",
    "ARCF_DRILLDOWN_ITEMS",
    "ARCF_BANK_EVIDENCE",
    "ARCF_RECALC_JOBS",
    "ARCF_AUDIT_LOG",
    "ARCF_RPT_CACHE",
    *DP_TABLE_NAMES,
    "ARCF_FX_RATE_MONTHLY",
)


def _band_state(br: Any) -> Dict[str, Any]:
    """Extract band calibration state fields from a band record (or None)."""
    if br is None:
        return {"k_src": None, "k_fac": None, "n_ex": None, "n_don": None}
    n_don = getattr(br, "N_PAST_DONOR", None)
    k_fac = getattr(br, "K_FACTOR", None)
    n_ex = getattr(br, "N_PAST_EXACT", None)
    return {
        "k_src": str(getattr(br, "K_SOURCE", "") or "") or None,
        "k_fac": float(k_fac) if k_fac is not None and pd.notna(k_fac) else None,
        "n_ex": int(n_ex) if n_ex is not None and pd.notna(n_ex) else None,
        "n_don": int(n_don) if n_don is not None and pd.notna(n_don) else 0,
    }


def _clean_cell(value: Any, *, is_bool: bool, conn) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if pd.isna(value):
        return None
    if is_bool:
        if isinstance(value, str):
            flag = value.strip().lower() in ("1", "true", "yes", "t")
        else:
            flag = bool(int(value)) if isinstance(value, (int, float)) else bool(value)
        return _bool_param(conn, flag)
    return value


def _bulk_insert_table(
    conn,
    table: str,
    df: pd.DataFrame,
    *,
    bool_cols: Iterable[str],
    ts_cols: Iterable[str],
    now_ts: Any,
    company_override: Optional[str] = None,
) -> int:
    if df.empty:
        return 0
    work = df.copy()
    if company_override and "COMPANY_CODE" in work.columns:
        work["COMPANY_CODE"] = company_override.upper()

    spec_cols = [c[0] for c in TABLE_SPECS[table]]
    cols = [c for c in spec_cols if c in work.columns]
    for tc in ts_cols:
        if tc not in cols and tc in spec_cols:
            cols.append(tc)

    bool_set = set(bool_cols)
    ts_set = set(ts_cols)
    col_sql = ", ".join(f'"{c}"' for c in cols)
    param_sql = ", ".join(f":{c.lower()}" for c in cols)
    stmt = text(f'INSERT INTO "{table}" ({col_sql}) VALUES ({param_sql})')

    records: List[Dict[str, Any]] = []
    for row in work.to_dict("records"):
        rec: Dict[str, Any] = {}
        for c in cols:
            if c in ts_set and (c not in row or pd.isna(row.get(c))):
                rec[c.lower()] = now_ts
            else:
                rec[c.lower()] = _clean_cell(row.get(c), is_bool=(c in bool_set), conn=conn)
        records.append(rec)

    # Batch inserts in chunks of 500 for HANA & SQLite efficiency
    for start in range(0, len(records), 500):
        conn.execute(stmt, records[start : start + 500])
    return len(records)


def seed_from_bundle(
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    *,
    replace: bool = False,
    company_code: Optional[str] = None,
) -> Dict[str, int]:
    """Load canonical ``ARCF_DP_*``, ``ARCF_FX_RATE_MONTHLY``, and ``ARCF_*`` from ``bundle_dir``."""
    load_dotenv(API_DIR / ".env")
    engine = get_engine()
    co_override = (company_code or os.getenv("SEED_COMPANY_CODE") or "").strip().upper() or None

    counts: Dict[str, int] = {
        "runs": 0,
        "forecast_lines": 0,
        "submissions": 0,
        "submission_lines": 0,
        "org_detail": 0,
        "bank_evidence": 0,
        "drilldown_items": 0,
        "dp_tables_rows": 0,
        "fx_rates": 0,
    }

    with engine.begin() as conn:
        schema = ensure_schema(conn)
        print(f"Target schema verified: {schema}")

        existing_runs = conn.execute(text('SELECT COUNT(*) FROM "ARCF_FORECAST_RUNS"')).scalar() or 0
        if existing_runs > 0 and not replace:
            print(f"ARCF_FORECAST_RUNS already has {existing_runs} rows. Use --replace to re-seed.")
            return counts

        if replace:
            for tbl in CLEAR_ORDER:
                conn.execute(text(f'DELETE FROM "{tbl}"'))

        now_ts = _ts_param(conn)
        loaded_co = co_override or "DEMO"
        run_id_map: Dict[str, str] = {}
        sub_id_map: Dict[str, str] = {}

        for tbl, fname, bool_cols, ts_cols in BUNDLE_LOAD_ORDER:
            path = Path(bundle_dir) / fname
            if not path.exists():
                continue
            # Keep identifier/date columns as text so leading zeros and ISO strings stay exact
            df = pd.read_csv(path, dtype={"COMPANY_CODE": str, "BG": str, "BUSINESS_GROUP": str, "PLAN_VERSION": str, "PAYMENT_TERMS": str, "DAY_LIMIT": str, "FIXED_DAY": str, "ADD_MONTHS": str, "DAYS_1": str, "DAYS_2": str, "DAYS_3": str, "FIXED_DAY_1": str, "ADD_MONTHS_1": str, "ITEM_NO": str, "DIST_CHANNEL": str, "DIVISION": str, "GL_ACCOUNT": str, "BANK_POSTING_DOC": str, "CUSTOMER_DOC_IN_BANK": str})
            if not df.empty and "COMPANY_CODE" in df.columns and not co_override:
                loaded_co = str(df["COMPANY_CODE"].dropna().iloc[0]).upper()

            # Mint fresh UUIDs on every seed so re-seeding with --replace never leaves matching old IDs
            if tbl == "ARCF_FORECAST_RUNS" and "RUN_ID" in df.columns:
                run_id_map = {str(old): new_id() for old in df["RUN_ID"]}
                df["RUN_ID"] = df["RUN_ID"].astype(str).map(run_id_map)
            elif tbl == "ARCF_FORECAST_LINES":
                if "RUN_ID" in df.columns:
                    df["RUN_ID"] = df["RUN_ID"].astype(str).map(lambda x: run_id_map.get(x, x))
                if "LINE_ID" in df.columns:
                    df["LINE_ID"] = [new_id() for _ in range(len(df))]
            elif tbl == "ARCF_SUBMISSIONS":
                if "RUN_ID" in df.columns:
                    df["RUN_ID"] = df["RUN_ID"].astype(str).map(lambda x: run_id_map.get(x, x))
                if "SUBMISSION_ID" in df.columns:
                    sub_id_map = {str(old): new_id() for old in df["SUBMISSION_ID"]}
                    df["SUBMISSION_ID"] = df["SUBMISSION_ID"].astype(str).map(sub_id_map)
            elif tbl == "ARCF_SUBMISSION_LINES":
                if "SUBMISSION_ID" in df.columns:
                    df["SUBMISSION_ID"] = df["SUBMISSION_ID"].astype(str).map(lambda x: sub_id_map.get(x, x))
                if "SUB_LINE_ID" in df.columns:
                    df["SUB_LINE_ID"] = [new_id() for _ in range(len(df))]
            elif tbl == "ARCF_ORG_DETAIL" and "DETAIL_ID" in df.columns:
                df["DETAIL_ID"] = [new_id() for _ in range(len(df))]
                if "RUN_ID" in df.columns:
                    df["RUN_ID"] = df["RUN_ID"].astype(str).map(lambda x: run_id_map.get(x, x))
            elif tbl == "ARCF_DRILLDOWN_ITEMS" and "ITEM_ID" in df.columns:
                df["ITEM_ID"] = [new_id() for _ in range(len(df))]
            elif tbl == "ARCF_BANK_EVIDENCE" and "EVIDENCE_ID" in df.columns:
                df["EVIDENCE_ID"] = [new_id() for _ in range(len(df))]
            n = _bulk_insert_table(
                conn,
                tbl,
                df,
                bool_cols=bool_cols,
                ts_cols=ts_cols,
                now_ts=now_ts,
                company_override=co_override,
            )
            if tbl == "ARCF_FORECAST_RUNS":
                counts["runs"] = n
            elif tbl == "ARCF_FORECAST_LINES":
                counts["forecast_lines"] = n
            elif tbl == "ARCF_SUBMISSIONS":
                counts["submissions"] = n
            elif tbl == "ARCF_SUBMISSION_LINES":
                counts["submission_lines"] = n
            elif tbl == "ARCF_ORG_DETAIL":
                counts["org_detail"] = n
            elif tbl == "ARCF_DRILLDOWN_ITEMS":
                counts["drilldown_items"] = n
            elif tbl == "ARCF_BANK_EVIDENCE":
                counts["bank_evidence"] = n
            elif tbl == "ARCF_FX_RATE_MONTHLY":
                counts["fx_rates"] = n
            elif tbl.startswith("ARCF_DP_"):
                counts["dp_tables_rows"] += n

        # Ensure submission timestamps are populated on closed cycles
        conn.execute(
            text(
                'UPDATE "ARCF_SUBMISSIONS" SET "SUBMITTED_AT" = :ts '
                'WHERE "STATUS" = \'CLOSED_HISTORICAL\' AND "SUBMITTED_AT" IS NULL'
            ),
            {"ts": now_ts},
        )

        write_audit_event(
            conn,
            origin_cycle=DEFAULT_ACTIVE_CYCLE,
            company_code=loaded_co,
            actor_user="system-seed",
            actor_role="system",
            action="INITIAL_DATA_SEEDED",
            entity_type="FORECAST_RUN",
            entity_id=DEFAULT_ACTIVE_CYCLE,
            payload=counts,
        )
    return counts


def seed_from_cache(bundle_or_cache_dir: Path = DEFAULT_BUNDLE_DIR, replace: bool = False) -> Dict[str, int]:
    """Backwards-compatible entry point delegating to :func:`seed_from_bundle`."""
    target = Path(bundle_or_cache_dir)
    if not (target / "arcf_runs.csv.gz").exists():
        target = DEFAULT_BUNDLE_DIR
    return seed_from_bundle(target, replace=replace)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seed canonical ARCF_DP_* Data Products and ARCF_* Workbench tables from api/sample_data/."
    )
    parser.add_argument("--replace", action="store_true", help="Clear existing ARCF_* and ARCF_DP_* rows before seeding")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR, help="Path to sample_data bundle directory")
    parser.add_argument("--company-code", default=None, help="Optional company code override")
    args = parser.parse_args()

    counts = seed_from_bundle(args.bundle_dir, replace=args.replace, company_code=args.company_code)
    print(f"Seeding complete: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
