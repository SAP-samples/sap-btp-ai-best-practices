"""SAP HANA readers for canonical ERP-fact Data Products (``ARCF_DP_*``) and app forecast tables.

In production, SAP BDC / Datasphere / Databricks populates the ``ARCF_DP_*`` Data Product tables
from ERP FI, Bank, SD, and Demand Plan sources. The ``api/`` forecasting engine and Workbench
read strictly from these derived tables (never raw ERP staging tables).
"""

from __future__ import annotations

import json
import logging
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from sqlalchemy import text

from ..db.connection import get_engine, is_sqlite_engine, row_to_dict

logger = logging.getLogger(__name__)

READ_BLOCK_ROWS = 200_000


def hana_table_present(conn, table_name: str) -> bool:
    """Return True when ``table_name`` exists in the active HANA schema or SQLite DB."""
    if is_sqlite_engine(conn.engine):
        return bool(
            conn.execute(
                text("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=:t"),
                {"t": table_name},
            ).scalar()
        )
    return bool(
        conn.execute(
            text(
                """
                SELECT COUNT(*) FROM SYS.TABLES
                WHERE SCHEMA_NAME = CURRENT_SCHEMA AND TABLE_NAME = :t
                """
            ),
            {"t": table_name.upper()},
        ).scalar()
    )


def _column_piece(values: Sequence[Any]) -> pd.Series:
    """Values of one column of a block of rows; decimals become floats (a ``Decimal`` takes about 100 bytes)."""
    piece = pd.Series(values)
    if piece.dtype == object:
        first = next((v for v in values if v is not None), None)
        if isinstance(first, Decimal):
            return pd.to_numeric(piece)
    return piece


def _join_pieces(pieces: List[pd.Series]) -> pd.Series:
    """Join the blocks of a column; a block without values takes the type of the others."""
    typed = next((p.dtype for p in pieces if not (p.dtype == object and p.isna().all())), None)
    if typed is not None:
        pieces = [p.astype(typed) if p.dtype == object and p.isna().all() and typed.kind not in "biu" else p for p in pieces]
    return pd.concat(pieces, ignore_index=True)


def _read_frame(conn, sql: str, params: Dict[str, Any]) -> pd.DataFrame:
    """Run a query and return a table, read in blocks of tuples.

    The tables have millions of rows: one dictionary per row would need several GB.

    Args:
        conn: database connection.
        sql: query.
        params: its parameters.

    Returns:
        Table with lower-case columns; empty (without columns) when the query returns no rows.
    """
    result = conn.execution_options(stream_results=True).execute(text(sql), params)
    names = [str(k).lower() for k in result.keys()]
    pieces: List[List[pd.Series]] = [[] for _ in names]
    for block in result.partitions(READ_BLOCK_ROWS):
        for column, values in zip(pieces, zip(*block)):
            column.append(_column_piece(values))
    if not pieces[0]:
        return pd.DataFrame()
    return pd.DataFrame({n: _join_pieces(p) for n, p in zip(names, pieces)})


def check_dp_readiness(company_code: str) -> Dict[str, int]:
    """Return row counts of required ``ARCF_DP_*`` Data Product tables for ``company_code``."""
    co = company_code.upper()
    engine = get_engine()
    counts: Dict[str, int] = {}
    per_company_tables = (
        "ARCF_DP_INVOICE",
        "ARCF_DP_PAYMENT_EVENT",
        "ARCF_DP_CREDIT_ALLOCATION",
        "ARCF_DP_OPEN_ORDER_SNAPSHOT",
        "ARCF_DP_INVOICE_ORDER_LINK",
        "ARCF_DP_DEMAND_PLAN",
        "ARCF_DP_BANK_ACTUALS_MONTHLY",
        "ARCF_DP_CUSTOMER_TERMS",
        "ARCF_DP_CYCLE_CALENDAR",
        "ARCF_DP_PAYMENT_TERMS",
    )
    with engine.connect() as conn:
        for tbl in per_company_tables:
            if not hana_table_present(conn, tbl):
                counts[tbl] = 0
            else:
                counts[tbl] = int(
                    conn.execute(
                        text(f'SELECT COUNT(*) FROM "{tbl}" WHERE "COMPANY_CODE" = :co'),
                        {"co": co},
                    ).scalar()
                    or 0
                )
    return counts


def fetch_dp_invoices(company_code: str) -> pd.DataFrame:
    """Load canonical AR invoices from ``ARCF_DP_INVOICE`` mapped to model columns."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_INVOICE"):
            return pd.DataFrame()
        df = _read_frame(
            conn,
            """
                SELECT
                    "ITEM_KEY", "ROOT_INVOICE_KEY", "COMPANY_CODE", "CUSTOMER_ID",
                    "CURRENCY", "POSTING_DATE", "ENTRY_DATE", "DOCUMENT_DATE",
                    "CLEARING_DATE", "NET_DUE_DATE", "PAYMENT_TERMS",
                    "AMOUNT_DC", "AMOUNT_LC", "ITEM_ROLE", "IS_REVERSED", "IN_WINDOW",
                    "SALES_ORG", "SOLD_TO", "DIST_CHANNEL", "DIVISION"
                FROM "ARCF_DP_INVOICE"
                WHERE "COMPANY_CODE" = :co
                ORDER BY "ITEM_KEY" ASC
                """,
            {"co": company_code.upper()},
        )
    if df.empty:
        return pd.DataFrame()
    df = df.rename(
        columns={
            "item_key": "ITEM_KEY",
            "root_invoice_key": "ROOT_INVOICE_KEY",
            "company_code": "BUKRS",
            "customer_id": "KUNNR",
            "currency": "WAERS",
            "posting_date": "BUDAT",
            "entry_date": "CPUDT",
            "document_date": "BLDAT",
            "clearing_date": "AUGDT",
            "net_due_date": "NET_DUE_DATE",
            "payment_terms": "ZTERM",
            "amount_dc": "WRBTR",
            "amount_lc": "DMBTR",
            "item_role": "ITEM_ROLE",
            "is_reversed": "IS_REVERSED",
            "in_window": "IN_WINDOW",
            "sales_org": "SALES_ORG",
            "sold_to": "SOLD_TO",
            "dist_channel": "DIST_CHANNEL",
            "division": "DIVISION",
        }
    )
    for col in ("BUDAT", "CPUDT", "BLDAT", "AUGDT", "NET_DUE_DATE"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("WRBTR", "DMBTR"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["IS_REVERSED"] = df["IS_REVERSED"].astype(bool)
    df["IN_WINDOW"] = df["IN_WINDOW"].astype(bool)
    df["SALES_ORG"] = df["SALES_ORG"].fillna("").astype(str).str.strip()
    df["WAERS"] = df["WAERS"].fillna("").astype(str).str.strip().str.upper()
    return df


def fetch_dp_payment_events(company_code: str) -> pd.DataFrame:
    """Load canonical AR payment events from ``ARCF_DP_PAYMENT_EVENT``."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_PAYMENT_EVENT"):
            return pd.DataFrame()
        df = _read_frame(
            conn,
            """
                SELECT
                    "ROOT_INVOICE_KEY", "EVENT_TYPE", "LABEL_SOURCE",
                    "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_DC", "PAID_AMOUNT_LC"
                FROM "ARCF_DP_PAYMENT_EVENT"
                WHERE "COMPANY_CODE" = :co
                ORDER BY "ROOT_INVOICE_KEY" ASC, "EVENT_ID" ASC
                """,
            {"co": company_code.upper()},
        )
    if df.empty:
        return pd.DataFrame(
            columns=[
                "ROOT_INVOICE_KEY",
                "EVENT_TYPE",
                "LABEL_SOURCE",
                "EVENT_DATE",
                "KNOWN_DATE",
                "PAID_AMOUNT_DC",
                "PAID_AMOUNT_LC",
            ]
        )
    df = df.rename(columns=str.upper)
    for col in ("EVENT_DATE", "KNOWN_DATE"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("PAID_AMOUNT_DC", "PAID_AMOUNT_LC"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def fetch_dp_credit_allocations(company_code: str) -> pd.DataFrame:
    """Load the credits from ``ARCF_DP_CREDIT_ALLOCATION``, summed per invoice and known date."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_CREDIT_ALLOCATION"):
            return pd.DataFrame()
        df = _read_frame(
            conn,
            """
                SELECT
                    "ROOT_INVOICE_KEY", "KNOWN_DATE",
                    SUM("CREDIT_AMOUNT_DC") AS "CREDIT_AMOUNT_DC", SUM("CREDIT_AMOUNT_LC") AS "CREDIT_AMOUNT_LC"
                FROM "ARCF_DP_CREDIT_ALLOCATION"
                WHERE "COMPANY_CODE" = :co
                GROUP BY "ROOT_INVOICE_KEY", "KNOWN_DATE"
                ORDER BY "ROOT_INVOICE_KEY" ASC, "KNOWN_DATE" ASC
                """,
            {"co": company_code.upper()},
        )
    if df.empty:
        return pd.DataFrame(
            columns=["ROOT_INVOICE_KEY", "KNOWN_DATE", "CREDIT_AMOUNT_DC", "CREDIT_AMOUNT_LC"]
        )
    df = df.rename(columns=str.upper)
    df["KNOWN_DATE"] = pd.to_datetime(df["KNOWN_DATE"], errors="coerce")
    for col in ("CREDIT_AMOUNT_DC", "CREDIT_AMOUNT_LC"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df


def fetch_dp_open_order_snapshots(company_code: str) -> pd.DataFrame:
    """Load monthly open sales order item snapshots from ``ARCF_DP_OPEN_ORDER_SNAPSHOT``."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_OPEN_ORDER_SNAPSHOT"):
            return pd.DataFrame()
        df = _read_frame(
            conn,
            """
                SELECT
                    "SNAPSHOT_DATE", "ORDER_ID", "ITEM_NO", "PAYER_ID", "CURRENCY",
                    "SALES_ORG", "ORDER_TYPE", "PAYMENT_TERMS", "STATUS",
                    "OPEN_DC", "OPEN_LC", "ORDER_DATE", "REQ_DELIVERY_DATE",
                    "IS_DELIVERED", "IS_CONFIRMED", "DELIVERED_SHARE", "CONFIRMED_SHARE"
                FROM "ARCF_DP_OPEN_ORDER_SNAPSHOT"
                WHERE "COMPANY_CODE" = :co
                ORDER BY "SNAPSHOT_DATE" ASC, "ORDER_ID" ASC, "ITEM_NO" ASC
                """,
            {"co": company_code.upper()},
        )
    if df.empty:
        return pd.DataFrame()
    df = df.rename(
        columns={
            "snapshot_date": "ORIGIN",
            "order_id": "VBELN",
            "item_no": "POSNR",
            "payer_id": "PAYER",
            "currency": "WAERK",
            "sales_org": "VKORG",
            "order_type": "AUART",
            "payment_terms": "ZTERM",
            "status": "STATUS",
            "open_dc": "OPEN_DC",
            "open_lc": "OPEN_EUR",
            "order_date": "ERDAT",
            "req_delivery_date": "EDATU_T0",
            "is_delivered": "IS_DELIVERED",
            "is_confirmed": "IS_CONFIRMED",
            "delivered_share": "DELIVERED_SHARE",
            "confirmed_share": "CONFIRMED_SHARE",
        }
    )
    for col in ("DELIVERED_SHARE", "CONFIRMED_SHARE"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("ORIGIN", "ERDAT", "EDATU_T0"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("OPEN_DC", "OPEN_EUR"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["IS_DELIVERED"] = df["IS_DELIVERED"].astype(bool)
    df["IS_CONFIRMED"] = df["IS_CONFIRMED"].astype(bool)
    df["WAERK"] = df["WAERK"].fillna("").astype(str).str.strip().str.upper()
    df["VKORG"] = df["VKORG"].fillna("").astype(str).str.strip()
    return df


def fetch_dp_invoice_order_links(company_code: str) -> pd.DataFrame:
    """Load invoice-to-order allocation links from ``ARCF_DP_INVOICE_ORDER_LINK``."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_INVOICE_ORDER_LINK"):
            return pd.DataFrame()
        df = _read_frame(
            conn,
            """
                SELECT "ROOT_INVOICE_KEY", "ORDER_ID", "ITEM_NO", "ALLOC_SHARE"
                FROM "ARCF_DP_INVOICE_ORDER_LINK"
                WHERE "COMPANY_CODE" = :co
                ORDER BY "ROOT_INVOICE_KEY" ASC, "ORDER_ID" ASC, "ITEM_NO" ASC
                """,
            {"co": company_code.upper()},
        )
    if df.empty:
        return pd.DataFrame(columns=["ROOT_INVOICE_KEY", "VBELN", "POSNR", "ALLOC_SHARE"])
    df = df.rename(
        columns={
            "root_invoice_key": "ROOT_INVOICE_KEY",
            "order_id": "VBELN",
            "item_no": "POSNR",
            "alloc_share": "ALLOC_SHARE",
        }
    )
    df["ALLOC_SHARE"] = pd.to_numeric(df["ALLOC_SHARE"], errors="coerce").fillna(1.0)
    return df


def fetch_dp_demand_plan(company_code: str, version: Optional[str] = None) -> pd.DataFrame:
    """Load sales / demand plan snapshots from ``ARCF_DP_DEMAND_PLAN``."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_DEMAND_PLAN"):
            return pd.DataFrame()
        sql = """
            SELECT "SNAPSHOT_DATE", "PLAN_VERSION", "SALES_ORG", "PLAN_MONTH", "PLAN_LC", "CURRENCY"
            FROM "ARCF_DP_DEMAND_PLAN"
            WHERE "COMPANY_CODE" = :co
        """
        params: Dict[str, Any] = {"co": company_code.upper()}
        if version:
            sql += ' AND "PLAN_VERSION" = :ver'
            params["ver"] = str(version)
        sql += ' ORDER BY "SNAPSHOT_DATE" ASC, "PLAN_VERSION" ASC, "SALES_ORG" ASC, "PLAN_MONTH" ASC'
        df = _read_frame(conn, sql, params)
    if df.empty:
        return pd.DataFrame(
            columns=["SNAPSHOT_DATE", "PLAN_VERSION", "SALES_ORG", "TARGET_MONTH", "PLAN_EUR", "CURRENCY"]
        )
    df = df.rename(
        columns={
            "snapshot_date": "SNAPSHOT_DATE",
            "plan_version": "PLAN_VERSION",
            "sales_org": "SALES_ORG",
            "plan_month": "TARGET_MONTH",
            "plan_lc": "PLAN_EUR",
            "currency": "CURRENCY",
        }
    )
    df["SNAPSHOT_DATE"] = pd.to_datetime(df["SNAPSHOT_DATE"], errors="coerce")
    df["PLAN_EUR"] = pd.to_numeric(df["PLAN_EUR"], errors="coerce").fillna(0.0)
    return df


def fetch_dp_customer_terms(company_code: str) -> pd.DataFrame:
    """Load customer default payment terms from ``ARCF_DP_CUSTOMER_TERMS``."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_CUSTOMER_TERMS"):
            return pd.DataFrame(columns=["KUNNR", "ZTERM"])
        df = _read_frame(
            conn,
            """
                SELECT "CUSTOMER_ID", "PAYMENT_TERMS"
                FROM "ARCF_DP_CUSTOMER_TERMS"
                WHERE "COMPANY_CODE" = :co
                ORDER BY "CUSTOMER_ID" ASC
                """,
            {"co": company_code.upper()},
        )
    if df.empty:
        return pd.DataFrame(columns=["KUNNR", "ZTERM"])
    return df.rename(
        columns={"customer_id": "KUNNR", "payment_terms": "ZTERM"}
    )


def fetch_dp_payment_terms(company_code: str) -> pd.DataFrame:
    """Load the payment terms of a company code from ``ARCF_DP_PAYMENT_TERMS`` with SAP field names."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_PAYMENT_TERMS"):
            return pd.DataFrame()
        df = _read_frame(
            conn,
            """
                SELECT
                    "PAYMENT_TERMS", "DAY_LIMIT", "BASELINE_RULE", "FIXED_DAY",
                    "ADD_MONTHS", "DAYS_1", "DAYS_2", "DAYS_3", "FIXED_DAY_1", "ADD_MONTHS_1"
                FROM "ARCF_DP_PAYMENT_TERMS"
                WHERE "COMPANY_CODE" = :co
                ORDER BY "PAYMENT_TERMS" ASC, "DAY_LIMIT" ASC
                """,
            {"co": company_code.upper()},
        )
    if df.empty:
        return pd.DataFrame()
    return df.rename(
        columns={
            "payment_terms": "ZTERM",
            "day_limit": "ZTAGG",
            "baseline_rule": "ZDART",
            "fixed_day": "ZFAEL",
            "add_months": "ZMONA",
            "days_1": "ZTAG1",
            "days_2": "ZTAG2",
            "days_3": "ZTAG3",
            "fixed_day_1": "ZSTG1",
            "add_months_1": "ZSMN1",
        }
    )


def fetch_dp_cycle_calendar(company_code: str) -> pd.DataFrame:
    """Load registered forecast cycle cut-off dates from ``ARCF_DP_CYCLE_CALENDAR``."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_CYCLE_CALENDAR"):
            return pd.DataFrame(
                columns=["ORIGIN_CYCLE", "CUTOFF_DATE", "DOWNLOAD_DATE", "CUTOFF_MODE"]
            )
        df = _read_frame(
            conn,
            """
                SELECT "ORIGIN_CYCLE", "CUTOFF_DATE", "DOWNLOAD_DATE", "CUTOFF_MODE"
                FROM "ARCF_DP_CYCLE_CALENDAR"
                WHERE "COMPANY_CODE" = :co
                ORDER BY "ORIGIN_CYCLE" ASC
                """,
            {"co": company_code.upper()},
        )
    if df.empty:
        return pd.DataFrame(
            columns=["ORIGIN_CYCLE", "CUTOFF_DATE", "DOWNLOAD_DATE", "CUTOFF_MODE"]
        )
    df = df.rename(columns=str.upper)
    df["CUTOFF_DATE"] = pd.to_datetime(df["CUTOFF_DATE"], errors="coerce")
    df["DOWNLOAD_DATE"] = pd.to_datetime(df["DOWNLOAD_DATE"], errors="coerce")
    return df


def fetch_open_ar_summary(company_code: str, cutoff_date: str) -> pd.DataFrame:
    """Read open third-party AR invoices as-of ``cutoff_date`` from ``ARCF_DP_INVOICE``."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_INVOICE"):
            return pd.DataFrame()
        rows = conn.execute(
            text(
                """
                SELECT
                    "CURRENCY" AS currency,
                    "CUSTOMER_ID" AS payer_id,
                    COUNT(*) AS invoice_count,
                    SUM("AMOUNT_DC") AS open_dc,
                    SUM("AMOUNT_LC") AS open_eur
                FROM "ARCF_DP_INVOICE"
                WHERE "COMPANY_CODE" = :co
                  AND "POSTING_DATE" <= :cutoff
                  AND "ENTRY_DATE" <= :cutoff
                  AND ("CLEARING_DATE" IS NULL OR "CLEARING_DATE" > :cutoff)
                GROUP BY "CURRENCY", "CUSTOMER_ID"
                """
            ),
            {"co": company_code.upper(), "cutoff": cutoff_date},
        ).mappings().all()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([row_to_dict(r) for r in rows])


def fetch_dp_bank_actuals_monthly(company_code: str) -> pd.DataFrame:
    """Read monthly customer bank receipts from ``ARCF_DP_BANK_ACTUALS_MONTHLY``.

    Returns:
        DataFrame with ``value_month`` (``YYYY-MM``), ``currency``, ``actual_febep_dc``,
        and ``line_count``; empty when the table has no rows for ``company_code``.
    """
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_BANK_ACTUALS_MONTHLY"):
            return pd.DataFrame()
        rows = conn.execute(
            text(
                """
                SELECT
                    "VALUE_MONTH" AS value_month,
                    "CURRENCY" AS currency,
                    "ACTUAL_BANK_DC" AS actual_febep_dc,
                    "LINE_COUNT" AS line_count
                FROM "ARCF_DP_BANK_ACTUALS_MONTHLY"
                WHERE "COMPANY_CODE" = :co
                ORDER BY "VALUE_MONTH" ASC, "CURRENCY" ASC
                """
            ),
            {"co": company_code.upper()},
        ).mappings().all()
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame([row_to_dict(r) for r in rows])
    frame["actual_febep_dc"] = frame["actual_febep_dc"].astype(float)
    return frame


def fetch_load_log(company_code: str) -> pd.DataFrame:
    """Steps of the data loads of a company code, oldest first.

    Returns:
        Rows of ``ARCF_DP_LOAD_LOG`` with upper-case columns; empty when nothing was logged.
    """
    with get_engine().connect() as conn:
        if not hana_table_present(conn, "ARCF_DP_LOAD_LOG"):
            return pd.DataFrame()
        rows = conn.execute(
            text('SELECT * FROM "ARCF_DP_LOAD_LOG" WHERE "COMPANY_CODE" = :co ORDER BY "STARTED_AT" ASC'), {"co": company_code.upper()}
        ).mappings().all()
    return pd.DataFrame([row_to_dict(r) for r in rows]).rename(columns=str.upper)


def fetch_data_until(company_code: str) -> Optional[str]:
    """Last day the loaded data of a company code covers (``YYYY-MM-DD``), or None when it is not known.

    It is the date of the last finished ``fi`` step, which loads the invoices and the bank lines.
    """
    log = fetch_load_log(company_code)
    if log.empty:
        return None
    done = log[(log["STEP"] == "fi") & (log["STATUS"] == "COMPLETED") & log["DATA_UNTIL"].notna()]
    return None if done.empty else str(done.iloc[-1]["DATA_UNTIL"])[:10]


def fetch_monthly_bank_actuals(company_code: str) -> pd.DataFrame:
    """Backwards-compatible alias for :func:`fetch_dp_bank_actuals_monthly`."""
    return fetch_dp_bank_actuals_monthly(company_code)


def fetch_customer_payment_history(
    company_code: str,
    account_id: str,
    cleared_from: str,
    cleared_to: str,
) -> List[Dict[str, Any]]:
    """Read cleared (paid) root invoices of one customer from ``ARCF_DP_INVOICE``.

    Scope: original invoices only (``ITEM_ROLE = 'ROOT'``) and non-reversed invoices,
    cleared strictly within ``[cleared_from, cleared_to]`` so callers never look past
    the forecast cut-off date.
    """
    table = "ARCF_DP_INVOICE"
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, table):
            return []
        not_reversed = 0 if is_sqlite_engine(conn.engine) else False
        rows = conn.execute(
            text(
                f"""
                SELECT
                    "CURRENCY" AS currency,
                    "POSTING_DATE" AS posting_date,
                    "CLEARING_DATE" AS clearing_date,
                    "AMOUNT_DC" AS amount_dc,
                    "NET_DUE_DATE" AS due_date,
                    "DOCUMENT_DATE" AS document_date
                FROM "{table}"
                WHERE "COMPANY_CODE" = :co
                  AND "CUSTOMER_ID" = :account_id
                  AND "CLEARING_DATE" IS NOT NULL
                  AND "CLEARING_DATE" >= :cleared_from
                  AND "CLEARING_DATE" <= :cleared_to
                  AND "ITEM_ROLE" = 'ROOT'
                  AND ("IS_REVERSED" IS NULL OR "IS_REVERSED" = :not_reversed)
                """
            ),
            {
                "co": company_code.upper(),
                "account_id": account_id,
                "cleared_from": cleared_from,
                "cleared_to": cleared_to,
                "not_reversed": not_reversed,
            },
        ).mappings().all()
    return [row_to_dict(r) for r in rows]


def get_cached_rpt_response(request_hash: str) -> Optional[Dict[str, Any]]:
    """Return a cached SAP-RPT-1.6 JSON response from ``ARCF_RPT_CACHE``, or None on miss."""
    engine = get_engine()
    with engine.connect() as conn:
        if not hana_table_present(conn, "ARCF_RPT_CACHE"):
            return None
        row = conn.execute(
            text('SELECT "RESPONSE_JSON" FROM "ARCF_RPT_CACHE" WHERE "REQUEST_HASH" = :h'),
            {"h": request_hash},
        ).first()
    if not row or not row[0]:
        return None
    try:
        return json.loads(str(row[0]))
    except json.JSONDecodeError:
        logger.warning("Corrupt RPT cache entry for hash %s; ignoring", request_hash[:12])
        return None


def put_cached_rpt_response(request_hash: str, model_name: str, response: Dict[str, Any]) -> None:
    """Persist one SAP-RPT-1.6 JSON response in ``ARCF_RPT_CACHE`` (idempotent upsert)."""
    engine = get_engine()
    payload_str = json.dumps(response)
    with engine.begin() as conn:
        if not hana_table_present(conn, "ARCF_RPT_CACHE"):
            return
        conn.execute(
            text('DELETE FROM "ARCF_RPT_CACHE" WHERE "REQUEST_HASH" = :h'),
            {"h": request_hash},
        )
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_RPT_CACHE" ("REQUEST_HASH", "MODEL_NAME", "RESPONSE_JSON")
                VALUES (:h, :m, :payload)
                """
            ),
            {"h": request_hash, "m": model_name, "payload": payload_str},
        )
