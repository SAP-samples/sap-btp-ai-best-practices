"""Idempotent SAP HANA schema initialization and table contract validation.

Follows SAP HANA SQL rules strictly:
* Never uses ``CREATE TABLE IF NOT EXISTS`` (unsupported in HANA DDL).
* Queries ``SYS.TABLES`` and validates expected columns against
  ``SYS.TABLE_COLUMNS`` before accepting an existing table.
* Uses project-specific ``ARCF_*`` table names to avoid collisions.
* Provides a thread-safe cached ``ensure_hana_ready()`` guard invoked both in
  FastAPI ``lifespan`` and before write operations.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from threading import Lock
from typing import Dict, List, Tuple

from sqlalchemy import text

from .connection import get_engine, is_sqlite_engine, resolve_current_schema

logger = logging.getLogger(__name__)

# Column definitions: (column_name, hana_type, sqlite_type, nullable)
ColumnSpec = Tuple[str, str, str, bool]

CONTRACT_FILE = Path(__file__).resolve().parent / "arcf_dp_contract.json"


def _contract_tables() -> Dict[str, List[ColumnSpec]]:
    """Tables that the data load delivers, from the contract file.

    Returns:
        Column specs per table.
    """
    tables = json.loads(CONTRACT_FILE.read_text(encoding="utf-8"))["tables"]
    return {name: [(c["name"], c["hana"], c["sqlite"], c["optional"]) for c in spec["columns"]] for name, spec in tables.items()}


TABLE_SPECS: Dict[str, List[ColumnSpec]] = {
    "ARCF_FORECAST_RUNS": [
        ("RUN_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("BG", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("VARIANT", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("BAND_METHOD", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("WITH_UNLINKED", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("CUTOFF_DATE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("DOWNLOAD_DATE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("PLAN_ROLE", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("PLAN_SNAPSHOT_DATE", "NVARCHAR(10)", "TEXT", True),
        ("RUN_TYPE", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("STATUS", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("IS_LATEST", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("TRIGGERED_BY", "NVARCHAR(120) NOT NULL", "TEXT NOT NULL", False),
        ("CREATED_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
        # Plain messages about the data of the run, one per line.
        ("DATA_WARNINGS", "NCLOB", "TEXT", True),
        # Data load the run was made with (ARCF_DP_LOAD_LOG).
        ("LOAD_ID", "NVARCHAR(36)", "TEXT", True),
    ],
    # Parameters of each company code (they describe a customer, so they are data and not code).
    "ARCF_COMPANY_CONFIG": [
        ("COMPANY_CODE", "NVARCHAR(10) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("BUSINESS_GROUP", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("LOCAL_CURRENCY", "NVARCHAR(5) NOT NULL", "TEXT NOT NULL", False),
        ("HEDGED_CURRENCIES", "NVARCHAR(200) NOT NULL", "TEXT NOT NULL", False),
    ],
    # Figures of the customer's current process for the month after each cycle.
    "ARCF_BASELINE_EXPOSURE": [
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("CURRENCY", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("RECEIPTS_DC", "DECIMAL(18, 2)", "REAL", True),
        ("EXPECTED_INVOICES_DC", "DECIMAL(18, 2)", "REAL", True),
        ("SOURCE", "NVARCHAR(200)", "TEXT", True),
    ],
    "ARCF_FORECAST_LINES": [
        ("LINE_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("RUN_ID", "NVARCHAR(36) NOT NULL", "TEXT NOT NULL", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("TARGET_MONTH", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("HORIZON", "INTEGER NOT NULL", "INTEGER NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("BG", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("CURRENCY", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("IS_HEDGED_FX", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("AI_OPEN_INVOICES", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("AI_OPEN_ORDERS", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("AI_SALES_PLAN", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("AI_UNLINKED_CASH", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("AI_TOTAL_DC", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("AI_TOTAL_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("FX_RATE_TO_EUR", "DOUBLE NOT NULL", "REAL NOT NULL", False),
        ("P10_DC", "DECIMAL(18, 2)", "REAL", True),
        ("P33_DC", "DECIMAL(18, 2)", "REAL", True),
        ("P50_DC", "DECIMAL(18, 2)", "REAL", True),
        ("P90_DC", "DECIMAL(18, 2)", "REAL", True),
        ("HALF_WIDTH_80_DC", "DECIMAL(18, 2)", "REAL", True),
        ("CONFIDENCE_TIER", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("CONFIDENCE_REASON", "NVARCHAR(300) NOT NULL", "TEXT NOT NULL", False),
        ("SHARE_VAR_A", "DOUBLE", "REAL", True),
        ("SHARE_VAR_F_RATE", "DOUBLE", "REAL", True),
        ("SHARE_VAR_F_VOL_B", "DOUBLE", "REAL", True),
        ("SHARE_VAR_F_VOL_C", "DOUBLE", "REAL", True),
        ("SHARE_VAR_U", "DOUBLE", "REAL", True),
        ("ACTUAL_FEBEP_DC", "DECIMAL(18, 2)", "REAL", True),
        ("ACTUAL_FEBEP_EUR", "DECIMAL(18, 2)", "REAL", True),
        ("ACTUAL_EVENTS_DC", "DECIMAL(18, 2)", "REAL", True),
        ("FBL5N_BASELINE_DC", "DECIMAL(18, 2)", "REAL", True),
        ("FBL5N_BASELINE_EUR", "DECIMAL(18, 2)", "REAL", True),
        ("BP_HIST_EXPECTED_INV_DC", "DECIMAL(18, 2)", "REAL", True),
        # Invoice-posting view (open item exposure): AI invoices issued in TARGET_MONTH (layers B + C
        # before the invoice-to-cash step) and the actual third-party invoices posted in that month.
        ("AI_INVOICES_DC", "DECIMAL(18, 2)", "REAL", True),
        ("ACTUAL_INVOICES_DC", "DECIMAL(18, 2)", "REAL", True),
        # Calibration state of the P10-P90 band (docs/band-calibration-backfill.md): K_SOURCE is
        # PRIOR (default width, no past forecasts), SHRUNK_* (few past forecasts, pulled toward the
        # default) or EXACT (at least 4 past forecasts of the same currency and horizon);
        # N_PAST_DONOR = past forecasts borrowed from the variant without sales plan.
        ("BAND_K_SOURCE", "NVARCHAR(20)", "TEXT", True),
        ("BAND_K_FACTOR", "DOUBLE", "REAL", True),
        ("BAND_N_PAST_EXACT", "INTEGER", "INTEGER", True),
        ("BAND_N_PAST_DONOR", "INTEGER", "INTEGER", True),
        # Pre-calibration independent standard deviation in document currency (used by
        # out-of-sample band calibration across closed historical runs).
        ("IND_SD_DC", "DECIMAL(18, 2)", "REAL", True),
        # Past errors behind the Student t quantile of the range. Empty in runs made before
        # December 2026, whose deviations came from another calculation.
        ("BAND_N_PAST_OBS", "INTEGER", "INTEGER", True),
        # Range of the AI invoice postings (AI_INVOICES_DC), docs/invoice-posting-uncertainty.md.
        # INV_IND_SD_DC is the deviation before calibration (open-order volume, sales plan and recent
        # average in quadrature); the P10-P90 range is calibrated on past invoice forecasts against the
        # invoices really posted. INV_SHARE_VAR_* split the invoice variance by source and sum to 1.
        ("INV_IND_SD_DC", "DECIMAL(18, 2)", "REAL", True),
        ("INV_P10_DC", "DECIMAL(18, 2)", "REAL", True),
        ("INV_P33_DC", "DECIMAL(18, 2)", "REAL", True),
        ("INV_P90_DC", "DECIMAL(18, 2)", "REAL", True),
        ("INV_HALF_WIDTH_80_DC", "DECIMAL(18, 2)", "REAL", True),
        ("INV_CONFIDENCE_TIER", "NVARCHAR(10)", "TEXT", True),
        ("INV_CONFIDENCE_REASON", "NVARCHAR(300)", "TEXT", True),
        ("INV_BAND_K_SOURCE", "NVARCHAR(20)", "TEXT", True),
        ("INV_BAND_K_FACTOR", "DOUBLE", "REAL", True),
        ("INV_BAND_N_PAST_OBS", "INTEGER", "INTEGER", True),
        ("INV_SHARE_VAR_B", "DOUBLE", "REAL", True),
        ("INV_SHARE_VAR_PLAN", "DOUBLE", "REAL", True),
        ("INV_SHARE_VAR_C0", "DOUBLE", "REAL", True),
    ],
    # Range of the totals over several currencies (EUR), written with the lines of the run.
    "ARCF_FORECAST_SEGMENT_BANDS": [
        ("BAND_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("RUN_ID", "NVARCHAR(36) NOT NULL", "TEXT NOT NULL", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("TARGET_MONTH", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("HORIZON", "INTEGER NOT NULL", "INTEGER NOT NULL", False),
        ("SEGMENT", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("FORECAST_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("IND_SD_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("P10_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("P33_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("P50_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("P90_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("HALF_WIDTH_80_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("K_SOURCE", "NVARCHAR(20)", "TEXT", True),
        ("K_FACTOR", "DOUBLE", "REAL", True),
        ("N_PAST_EXACT", "INTEGER", "INTEGER", True),
        ("N_PAST_OBS", "INTEGER", "INTEGER", True),
        ("SHARE_VAR_U", "DOUBLE", "REAL", True),
    ],
    "ARCF_SUBMISSIONS": [
        ("SUBMISSION_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("BG", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("RUN_ID", "NVARCHAR(36) NOT NULL", "TEXT NOT NULL", False),
        ("VERSION_NO", "INTEGER NOT NULL", "INTEGER NOT NULL", False),
        ("STATUS", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("OWNER_USER", "NVARCHAR(120) NOT NULL", "TEXT NOT NULL", False),
        ("SUBMITTED_AT", "TIMESTAMP", "TEXT", True),
        ("REVIEWED_BY", "NVARCHAR(120)", "TEXT", True),
        ("REVIEWED_AT", "TIMESTAMP", "TEXT", True),
        ("REVIEW_COMMENT", "NCLOB", "TEXT", True),
        ("IS_CURRENT", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("UPDATED_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
    ],
    "ARCF_SUBMISSION_LINES": [
        ("SUB_LINE_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("SUBMISSION_ID", "NVARCHAR(36) NOT NULL", "TEXT NOT NULL", False),
        ("CURRENCY", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("HORIZON", "INTEGER NOT NULL", "INTEGER NOT NULL", False),
        ("TARGET_MONTH", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("AI_BASELINE_DC", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("BP_VALUE_DC", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("BP_DELTA_DC", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("BP_DELTA_PCT", "DOUBLE NOT NULL", "REAL NOT NULL", False),
        ("IS_EDITED", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("BP_REASON", "NCLOB", "TEXT", True),
        ("EDIT_SOURCE", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("EDITED_BY", "NVARCHAR(120)", "TEXT", True),
        ("EDITED_AT", "TIMESTAMP", "TEXT", True),
        # Open item exposure (the BP's expected invoice postings for next month):
        # the AI invoice forecast copied from the forecast line (immutable for this line) and
        # the BP's final value, prefilled with the AI value. Edited = BP differs from AI.
        ("AI_INVOICES_DC", "DECIMAL(18, 2)", "REAL", True),
        ("BP_INVOICES_DC", "DECIMAL(18, 2)", "REAL", True),
        ("BP_INVOICES_REASON", "NCLOB", "TEXT", True),
        ("INVOICES_EDIT_SOURCE", "NVARCHAR(20)", "TEXT", True),
        ("INVOICES_EDITED_BY", "NVARCHAR(120)", "TEXT", True),
        ("INVOICES_EDITED_AT", "TIMESTAMP", "TEXT", True),
    ],
    "ARCF_APPROVALS": [
        ("APPROVAL_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("SUBMISSION_ID", "NVARCHAR(36) NOT NULL", "TEXT NOT NULL", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("STATUS", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("APPROVED_BY", "NVARCHAR(120) NOT NULL", "TEXT NOT NULL", False),
        ("APPROVED_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
        ("EXPORTED_AT", "TIMESTAMP", "TEXT", True),
        ("EXPORT_FORMAT", "NVARCHAR(20)", "TEXT", True),
        ("ACKNOWLEDGED_AT", "TIMESTAMP", "TEXT", True),
        ("ACKNOWLEDGED_BY", "NVARCHAR(120)", "TEXT", True),
        ("SNAPSHOT_JSON", "NCLOB NOT NULL", "TEXT NOT NULL", False),
    ],
    "ARCF_NOTIFICATIONS": [
        ("NOTIFICATION_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("SUBMISSION_ID", "NVARCHAR(36)", "TEXT", True),
        ("TARGET_ROLE", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("KIND", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("TITLE", "NVARCHAR(200) NOT NULL", "TEXT NOT NULL", False),
        ("MESSAGE", "NCLOB NOT NULL", "TEXT NOT NULL", False),
        ("SENDER_USER", "NVARCHAR(120) NOT NULL", "TEXT NOT NULL", False),
        ("SENDER_ROLE", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("IS_READ", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("REPLY_TEXT", "NCLOB", "TEXT", True),
        ("CREATED_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
        ("READ_AT", "TIMESTAMP", "TEXT", True),
    ],
    # Per-user read status of ARCF_NOTIFICATIONS. A notification goes to every
    # user of the target role (and, for Business Partners, of its company code);
    # one row here per user who opened it, with that user's optional reply.
    # The IS_READ / READ_AT / REPLY_TEXT columns of ARCF_NOTIFICATIONS are kept
    # only for table-contract compatibility and are no longer used for status.
    "ARCF_NOTIFICATION_READS": [
        ("READ_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("NOTIFICATION_ID", "NVARCHAR(36) NOT NULL", "TEXT NOT NULL", False),
        ("USER_ID", "NVARCHAR(255) NOT NULL", "TEXT NOT NULL", False),
        ("USER_NAME", "NVARCHAR(120) NOT NULL", "TEXT NOT NULL", False),
        ("READ_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
        ("REPLY_TEXT", "NCLOB", "TEXT", True),
    ],
    "ARCF_AUDIT_LOG": [
        ("AUDIT_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("CREATED_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("ACTOR_USER", "NVARCHAR(120) NOT NULL", "TEXT NOT NULL", False),
        ("ACTOR_ROLE", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("ACTION", "NVARCHAR(50) NOT NULL", "TEXT NOT NULL", False),
        ("ENTITY_TYPE", "NVARCHAR(50) NOT NULL", "TEXT NOT NULL", False),
        ("ENTITY_ID", "NVARCHAR(36) NOT NULL", "TEXT NOT NULL", False),
        ("PAYLOAD_JSON", "NCLOB NOT NULL", "TEXT NOT NULL", False),
    ],
    "ARCF_ORG_DETAIL": [
        ("DETAIL_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("SALES_ORG", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("HORIZON_K", "INTEGER NOT NULL", "INTEGER NOT NULL", False),
        ("ISSUE_MONTH", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("PLAN_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("ALPHA", "DOUBLE NOT NULL", "REAL NOT NULL", False),
        ("ALPHA_SOURCE", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("EXPECTED_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("B_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("C_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("SNAPSHOT_DATE", "NVARCHAR(10)", "TEXT", True),
        ("SNAPSHOT_AGE_DAYS", "INTEGER", "INTEGER", True),
        ("UNSPLIT_EUR", "DECIMAL(18, 2)", "REAL", True),
        ("RAW_C_EUR", "DECIMAL(18, 2)", "REAL", True),
        ("BILLED_EUR", "DECIMAL(18, 2)", "REAL", True),
        ("IS_NEGATIVE", "BOOLEAN", "INTEGER", True),
        ("PLAN_VERSION", "NVARCHAR(20)", "TEXT", True),
        ("N_MONTHS", "INTEGER", "INTEGER", True),
        ("R_ORG", "DOUBLE", "REAL", True),
        ("R_TOTAL", "DOUBLE", "REAL", True),
        ("W", "DOUBLE", "REAL", True),
        ("RATIO_SD", "DOUBLE", "REAL", True),
        # Company code and run of the row; empty in rows written before December 2026.
        ("COMPANY_CODE", "NVARCHAR(10)", "TEXT", True),
        ("RUN_ID", "NVARCHAR(36)", "TEXT", True),
    ],
    "ARCF_DRILLDOWN_ITEMS": [
        ("ITEM_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("CURRENCY", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("LAYER", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("ACCOUNT_ID", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("ITEM_COUNT", "INTEGER NOT NULL", "INTEGER NOT NULL", False),
        ("OPEN_AMOUNT_DC", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("OPEN_AMOUNT_EUR", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("PREDICTED_H1_DC", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("AVG_PAYMENT_DELAY_DAYS", "DOUBLE", "REAL", True),
        ("SHARE_OF_LAYER_PCT", "DOUBLE", "REAL", True),
    ],
    "ARCF_BANK_EVIDENCE": [
        ("EVIDENCE_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("VALUE_DATE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("VALUE_MONTH", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("CURRENCY", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("AMOUNT_DC", "DECIMAL(18, 2) NOT NULL", "REAL NOT NULL", False),
        ("HOUSE_BANK", "NVARCHAR(20)", "TEXT", True),
        ("ACCOUNT_ID", "NVARCHAR(20)", "TEXT", True),
        ("GL_ACCOUNT", "NVARCHAR(20)", "TEXT", True),
        ("STATEMENT_NO", "INTEGER", "INTEGER", True),
        ("BANK_POSTING_DOC", "NVARCHAR(20)", "TEXT", True),
        ("CUSTOMER_DOC_IN_BANK", "NVARCHAR(20)", "TEXT", True),
        ("EVIDENCE_CLASS", "NVARCHAR(40) NOT NULL", "TEXT NOT NULL", False),
        ("INCLUDED_IN_ACTUALS", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("NOTES", "NVARCHAR(300)", "TEXT", True),
    ],
    "ARCF_RECALC_JOBS": [
        ("JOB_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("MODE", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("VARIANT", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("BAND_METHOD", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("WITH_UNLINKED", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("STATUS", "NVARCHAR(20) NOT NULL", "TEXT NOT NULL", False),
        ("CURRENT_STEP", "NVARCHAR(60) NOT NULL", "TEXT NOT NULL", False),
        ("PROGRESS_PCT", "INTEGER NOT NULL", "INTEGER NOT NULL", False),
        ("RESULT_RUN_ID", "NVARCHAR(36)", "TEXT", True),
        ("ERROR_MESSAGE", "NCLOB", "TEXT", True),
        ("TRIGGERED_BY", "NVARCHAR(120) NOT NULL", "TEXT NOT NULL", False),
        ("STARTED_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
        ("FINISHED_AT", "TIMESTAMP", "TEXT", True),
    ],
    "ARCF_AI_GUIDANCE": [
        ("GUIDANCE_ID", "NVARCHAR(36) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("RUN_ID", "NVARCHAR(36) NOT NULL", "TEXT NOT NULL", False),
        ("ORIGIN_CYCLE", "NVARCHAR(7) NOT NULL", "TEXT NOT NULL", False),
        ("COMPANY_CODE", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("CURRENCY", "NVARCHAR(10) NOT NULL", "TEXT NOT NULL", False),
        ("TARGET_ROLE", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("ENTRY_SOURCE", "NVARCHAR(40) NOT NULL", "TEXT NOT NULL", False),
        ("FOCUS_ALERT_ID", "NVARCHAR(100) NOT NULL", "TEXT NOT NULL", False),
        ("STATE_FINGERPRINT", "NVARCHAR(64) NOT NULL", "TEXT NOT NULL", False),
        ("IS_LATEST", "BOOLEAN NOT NULL", "INTEGER NOT NULL", False),
        ("MODEL_NAME", "NVARCHAR(80) NOT NULL", "TEXT NOT NULL", False),
        ("TRIGGER_SOURCE", "NVARCHAR(30) NOT NULL", "TEXT NOT NULL", False),
        ("GUIDANCE_JSON", "NCLOB NOT NULL", "TEXT NOT NULL", False),
        ("TOOLS_USED_JSON", "NCLOB NOT NULL", "TEXT NOT NULL", False),
        ("SKILLS_USED_JSON", "NCLOB NOT NULL", "TEXT NOT NULL", False),
        ("LATENCY_MS", "INTEGER", "INTEGER", True),
        ("CREATED_BY", "NVARCHAR(120) NOT NULL", "TEXT NOT NULL", False),
        ("CREATED_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
    ],
    # Canonical ERP-fact data products (ARCF_DP_*) and exchange rates, delivered by SAP BDC / Datasphere /
    # Databricks (or seeded from api/sample_data/ in demos). Their contract is a file that the reference ETL
    # reads too (a copy of it, see tests/unit/test_etl_standalone.py).
    **_contract_tables(),
    # Optional HANA-backed response cache for SAP-RPT-1.6 inference requests (keyed by SHA-256).
    "ARCF_RPT_CACHE": [
        ("REQUEST_HASH", "NVARCHAR(64) PRIMARY KEY", "TEXT PRIMARY KEY", False),
        ("MODEL_NAME", "NVARCHAR(80) NOT NULL", "TEXT NOT NULL", False),
        ("RESPONSE_JSON", "NCLOB NOT NULL", "TEXT NOT NULL", False),
        ("CREATED_AT", "TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL", "TEXT DEFAULT CURRENT_TIMESTAMP NOT NULL", False),
    ],
}

DP_TABLE_NAMES: Tuple[str, ...] = (
    "ARCF_DP_INVOICE",
    "ARCF_DP_PAYMENT_EVENT",
    "ARCF_DP_CREDIT_ALLOCATION",
    "ARCF_DP_OPEN_ORDER_SNAPSHOT",
    "ARCF_DP_INVOICE_ORDER_LINK",
    "ARCF_DP_DEMAND_PLAN",
    "ARCF_DP_BANK_ACTUALS_MONTHLY",
    "ARCF_DP_CUSTOMER_TERMS",
    "ARCF_DP_PAYMENT_TERMS",
    "ARCF_DP_CYCLE_CALENDAR",
)

_ready = False
_ready_lock = Lock()


def reset_schema_ready() -> None:
    """Reset cached readiness flag (used by unit tests)."""
    global _ready
    with _ready_lock:
        _ready = False


def _hana_table_exists(conn, schema: str, table: str) -> bool:
    return bool(
        conn.execute(
            text(
                """
                SELECT COUNT(*)
                FROM SYS.TABLES
                WHERE SCHEMA_NAME = :schema
                  AND TABLE_NAME = :table
                """
            ),
            {"schema": schema.upper(), "table": table.upper()},
        ).scalar()
    )


def _hana_validate_columns(conn, schema: str, table: str, specs: List[ColumnSpec]) -> None:
    """Check an existing HANA table against its specs.

    Missing nullable columns are added (``ALTER TABLE ... ADD``) so new optional fields can be
    rolled out without dropping data; a missing required column is an error.
    """
    rows = conn.execute(
        text(
            """
            SELECT COLUMN_NAME
            FROM SYS.TABLE_COLUMNS
            WHERE SCHEMA_NAME = :schema
              AND TABLE_NAME = :table
            """
        ),
        {"schema": schema.upper(), "table": table.upper()},
    ).fetchall()
    existing = {str(r[0]).upper() for r in rows}
    for name, hana_type, _, nullable in specs:
        if nullable and name.upper() not in existing:
            logger.info("Adding nullable column %s.%s", table, name)
            conn.execute(text(f'ALTER TABLE "{table}" ADD ("{name}" {hana_type})'))
            existing.add(name.upper())
    required = {spec[0].upper() for spec in specs}
    missing = sorted(required - existing)
    if missing:
        raise RuntimeError(
            f"HANA table {schema}.{table} exists but is missing required columns: {missing}"
        )


def _sqlite_table_exists(conn, table: str) -> bool:
    return bool(
        conn.execute(
            text("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=:table"),
            {"table": table},
        ).scalar()
    )


def ensure_schema(conn) -> str:
    """Create missing ARCF_* tables, validate existing table contracts and backfill new columns."""
    schema = ensure_table_specs(conn, TABLE_SPECS)
    backfill_submission_invoices(conn)
    return schema


def backfill_submission_invoices(conn) -> int:
    """Fill the invoice-posting fields of submission lines created before those columns existed.

    These fields hold the expected invoice postings for next month (open item exposure). Every code path
    that creates a submission line sets ``INVOICES_EDIT_SOURCE``, so a NULL source marks a line
    that predates the columns. Such a line gets the AI invoice forecast of its run and:

    * DRAFT: the BP value is prefilled with the AI value (what a new draft gets);
    * CLOSED_HISTORICAL: the BP value is the historical BP value (``BP_HIST_EXPECTED_INV_DC``);
    * any other status (submitted, approved, ...): no BP value, because the BP never entered one.

    The step is idempotent: after it runs every line has a source and is skipped next time.

    Args:
        conn: open SQLAlchemy connection (inside a transaction).

    Returns:
        Number of submission lines filled.
    """
    rows = conn.execute(
        text(
            """
            SELECT sl."SUB_LINE_ID", s."STATUS", fl."AI_INVOICES_DC", fl."BP_HIST_EXPECTED_INV_DC"
            FROM "ARCF_SUBMISSION_LINES" sl
            JOIN "ARCF_SUBMISSIONS" s ON s."SUBMISSION_ID" = sl."SUBMISSION_ID"
            LEFT JOIN "ARCF_FORECAST_LINES" fl
              ON fl."RUN_ID" = s."RUN_ID" AND fl."CURRENCY" = sl."CURRENCY" AND fl."HORIZON" = sl."HORIZON"
            WHERE sl."INVOICES_EDIT_SOURCE" IS NULL
            """
        )
    ).fetchall()
    for sub_line_id, status, ai_inv, bp_hist in rows:
        if status == "DRAFT":
            bp_inv, source = ai_inv, "AI_PREFILLED"
        elif status == "CLOSED_HISTORICAL":
            bp_inv, source = bp_hist, "HISTORICAL_FBL5N"
        else:
            bp_inv, source = None, "NOT_ENTERED"
        conn.execute(
            text(
                """
                UPDATE "ARCF_SUBMISSION_LINES"
                SET "AI_INVOICES_DC" = :ai_inv, "BP_INVOICES_DC" = :bp_inv, "INVOICES_EDIT_SOURCE" = :src
                WHERE "SUB_LINE_ID" = :sid
                """
            ),
            {
                "ai_inv": None if ai_inv is None else float(ai_inv),
                "bp_inv": None if bp_inv is None else float(bp_inv),
                "src": source,
                "sid": sub_line_id,
            },
        )
    if rows:
        logger.info("Backfilled invoice-posting fields on %d submission lines", len(rows))
    return len(rows)


def ensure_table_specs(conn, table_specs: Dict[str, List[ColumnSpec]]) -> str:
    """Create the tables of ``table_specs`` that are missing and validate the ones that exist.

    Args:
        conn: open SQLAlchemy connection (inside a transaction).
        table_specs: table name -> column specs ``(name, hana_type, sqlite_type, nullable)``.

    Returns:
        The active schema name.

    Raises:
        RuntimeError: when an existing HANA table lacks a required column.
    """
    sqlite_mode = is_sqlite_engine(conn.engine)
    schema = resolve_current_schema(conn)
    logger.info("Ensuring tables %s in %s (sqlite=%s)", sorted(table_specs), schema, sqlite_mode)

    for table_name, specs in table_specs.items():
        if sqlite_mode:
            if not _sqlite_table_exists(conn, table_name):
                cols_sql = ", ".join(f'"{name}" {sq_type}' for name, _, sq_type, _ in specs)
                conn.execute(text(f'CREATE TABLE "{table_name}" ({cols_sql})'))
            else:
                have = {str(r[1]).upper() for r in conn.execute(text(f'PRAGMA table_info("{table_name}")')).fetchall()}
                for name, _, sq_type, nullable in specs:
                    if nullable and name.upper() not in have:
                        conn.execute(text(f'ALTER TABLE "{table_name}" ADD COLUMN "{name}" {sq_type}'))
        else:
            if _hana_table_exists(conn, schema, table_name):
                _hana_validate_columns(conn, schema, table_name, specs)
            else:
                cols_sql = ", ".join(f'"{name}" {h_type}' for name, h_type, _, _ in specs)
                conn.execute(text(f'CREATE COLUMN TABLE "{table_name}" ({cols_sql})'))
    return schema


def ensure_hana_ready() -> str:
    """Process-cached one-time guard that ensures all ARCF_* tables exist."""
    global _ready
    if _ready:
        return "ready"
    with _ready_lock:
        if _ready:
            return "ready"
        engine = get_engine()
        with engine.begin() as conn:
            schema = ensure_schema(conn)
        _ready = True
        logger.info("ARCF_* database tables verified in schema %s", schema)
        return schema
