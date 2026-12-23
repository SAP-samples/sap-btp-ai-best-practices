"""HANA tables of the application: definitions and the automatic check.

The API calls :func:`ensure_schema` at startup (and once more on first use if
HANA was not reachable then). It creates every table of :data:`DDL_STATEMENTS`
that does not exist in the connection's current schema and adds the columns
of :data:`COLUMN_UPGRADES` to older tables. It never drops or changes data.

The current schema is the ``schema`` of the ``hana`` service binding (for
example ``AICOE``) or, without one, the login user's own schema. Every table
created is logged with the schema name, so a binding that points at the wrong
schema shows up in the log instead of silently looking empty.

The HANA setup script (``api/scripts/setup_hana_document_request_data.py``)
uses the same definitions and only adds the demo data.

Example:
    >>> with hana_connection(get_hana_engine()) as connection:  # doctest: +SKIP
    ...     ensure_schema(connection)
"""

from __future__ import annotations

import logging
import threading

from sqlalchemy import text
from sqlalchemy.engine import Connection

logger = logging.getLogger(__name__)

# All application tables, in drop order (used by the setup script's --drop-existing).
TABLES = [
    "document_email_drafts",
    "document_request_extractions",
    "document_request_emails",
    "document_request_fetch_state",
    "shipment_documents",
    "sales_order_item_details",
    "sales_order_status_lines",
    "scenario_source_emails",
    "order_status",
]

# CREATE statements, one per table. Keep in sync with the repository queries.
DDL_STATEMENTS = [
    (
        "shipment_documents",
        """
        CREATE COLUMN TABLE shipment_documents (
            document_id NVARCHAR(255) PRIMARY KEY,
            client_country NVARCHAR(10),
            sales_order_id NVARCHAR(40),
            outbound_delivery_id NVARCHAR(40),
            document_type NVARCHAR(80),
            file_name NVARCHAR(500),
            mime_type NVARCHAR(255),
            file_size_bytes INTEGER,
            raw_text NCLOB,
            file_content BLOB,
            source_path NVARCHAR(1000),
            is_active BOOLEAN,
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
    ),
    (
        "scenario_source_emails",
        """
        CREATE COLUMN TABLE scenario_source_emails (
            scenario_email_id NVARCHAR(255) PRIMARY KEY,
            scenario_id NVARCHAR(80),
            source_path NVARCHAR(1000),
            subject NVARCHAR(1000),
            sender NVARCHAR(500),
            email_date TIMESTAMP,
            body_preview NCLOB,
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
    ),
    (
        "sales_order_status_lines",
        """
        CREATE COLUMN TABLE sales_order_status_lines (
            status_line_id NVARCHAR(255) PRIMARY KEY,
            scenario_id NVARCHAR(80),
            scenario_email_id NVARCHAR(255),
            order_date NVARCHAR(40),
            order_time NVARCHAR(40),
            client_country NVARCHAR(10),
            route_id NVARCHAR(80),
            sales_order_id NVARCHAR(40),
            outbound_delivery_id NVARCHAR(40),
            document_type_code NVARCHAR(80),
            line_number NVARCHAR(40),
            product_id NVARCHAR(80),
            batch_number NVARCHAR(80),
            quantity_ordered NVARCHAR(80),
            quantity_packed NVARCHAR(80),
            dangerous_goods NVARCHAR(40),
            pick_date NVARCHAR(80),
            pack_box NVARCHAR(120),
            status_pick NVARCHAR(80),
            status_gi NVARCHAR(80),
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
    ),
    (
        "sales_order_item_details",
        """
        CREATE COLUMN TABLE sales_order_item_details (
            item_detail_id NVARCHAR(255) PRIMARY KEY,
            scenario_id NVARCHAR(80),
            scenario_email_id NVARCHAR(255),
            sales_order_id NVARCHAR(40),
            customer_ref NVARCHAR(255),
            order_type NVARCHAR(80),
            item_number NVARCHAR(40),
            sold_to_name NVARCHAR(500),
            quantity NVARCHAR(80),
            uom NVARCHAR(40),
            product_id NVARCHAR(80),
            lot_number NVARCHAR(80),
            description NVARCHAR(1000),
            line_weight_kg NVARCHAR(80),
            invoice_id NVARCHAR(80),
            invoice_date NVARCHAR(80),
            foreign_amount NVARCHAR(80),
            commodity_code NVARCHAR(80),
            commodity_description NVARCHAR(500),
            country_of_origin NVARCHAR(80),
            expiry_date NVARCHAR(80),
            manufacturing_date NVARCHAR(80),
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
    ),
    (
        "order_status",
        """
        CREATE COLUMN TABLE order_status (
            sales_order_id NVARCHAR(40) PRIMARY KEY,
            client_country NVARCHAR(10),
            picking_status NVARCHAR(40),
            packing_status NVARCHAR(40),
            pgi_status NVARCHAR(40),
            shipped BOOLEAN,
            shipped_date NVARCHAR(40),
            back_order BOOLEAN,
            expected_completion NVARCHAR(40)
        )
        """,
    ),
    (
        "document_request_fetch_state",
        """
        CREATE COLUMN TABLE document_request_fetch_state (
            mailbox_id NVARCHAR(255) PRIMARY KEY,
            last_successful_fetch_at TIMESTAMP,
            last_started_at TIMESTAMP,
            last_finished_at TIMESTAMP,
            last_status NVARCHAR(40),
            summary_json NCLOB,
            error_message NCLOB
        )
        """,
    ),
    (
        "document_request_emails",
        """
        CREATE COLUMN TABLE document_request_emails (
            gmail_message_id NVARCHAR(255) PRIMARY KEY,
            thread_id NVARCHAR(255),
            rfc_message_id NVARCHAR(500),
            sender_name NVARCHAR(255),
            sender_email NVARCHAR(320),
            subject NVARCHAR(1000),
            email_date TIMESTAMP,
            body NCLOB,
            fetched_at TIMESTAMP,
            processed_at TIMESTAMP,
            processing_status NVARCHAR(40),
            error_message NCLOB
        )
        """,
    ),
    (
        "document_request_extractions",
        """
        CREATE COLUMN TABLE document_request_extractions (
            extraction_id NVARCHAR(80) PRIMARY KEY,
            gmail_message_id NVARCHAR(255),
            model_name NVARCHAR(255),
            raw_model_output NCLOB,
            normalized_json NCLOB,
            is_document_request BOOLEAN,
            client_country NVARCHAR(10),
            sales_order_id NVARCHAR(40),
            reason NCLOB,
            confidence DECIMAL(6, 5),
            status NVARCHAR(40),
            validation_errors NCLOB,
            created_at TIMESTAMP
        )
        """,
    ),
    (
        "document_email_drafts",
        """
        CREATE COLUMN TABLE document_email_drafts (
            draft_id NVARCHAR(80) PRIMARY KEY,
            gmail_message_id NVARCHAR(255),
            extraction_id NVARCHAR(80),
            gmail_draft_id NVARCHAR(255),
            gmail_draft_message_id NVARCHAR(255),
            sent_message_id NVARCHAR(255),
            client_country NVARCHAR(10),
            to_email NVARCHAR(320),
            subject NVARCHAR(1000),
            body NCLOB,
            status NVARCHAR(40),
            selected_documents_json NCLOB,
            confidence DECIMAL(6, 5),
            explanation NCLOB,
            validation_errors_json NCLOB,
            raw_agent_output_json NCLOB,
            decided_by NVARCHAR(256),
            decided_at TIMESTAMP,
            created_at TIMESTAMP,
            updated_at TIMESTAMP
        )
        """,
    ),
]

# Columns added after the first release: (table, column, HANA type).
COLUMN_UPGRADES: list[tuple[str, str, str]] = [
    ("order_status", "client_country", "NVARCHAR(10)"),
    # Reviewer attribution (XSUAA logon name, "public" or "local-developer").
    ("document_email_drafts", "decided_by", "NVARCHAR(256)"),
    ("document_email_drafts", "decided_at", "TIMESTAMP"),
]

_lock = threading.Lock()
_checked = False


def current_schema(connection: Connection) -> str:
    """Return the connection's current HANA schema name."""
    return str(connection.execute(text("SELECT CURRENT_SCHEMA FROM DUMMY")).scalar())


def table_exists(connection: Connection, table_name: str) -> bool:
    """Return True when a table exists in the current HANA schema.

    Args:
        connection: Active HANA connection.
        table_name: Table name (case-insensitive).

    Returns:
        True when the table exists.
    """
    result = connection.execute(
        text("SELECT table_name FROM sys.tables WHERE schema_name = CURRENT_SCHEMA AND table_name = :table_name"),
        {"table_name": table_name.upper()},
    ).mappings().first()
    return result is not None


def column_exists(connection: Connection, table_name: str, column_name: str) -> bool:
    """Return True when a column exists on a table of the current schema.

    Args:
        connection: Active HANA connection.
        table_name: Table name to inspect.
        column_name: Column name to inspect.

    Returns:
        True when the column exists.
    """
    result = connection.execute(
        text(
            "SELECT column_name FROM sys.table_columns WHERE schema_name = CURRENT_SCHEMA "
            "AND table_name = :table_name AND column_name = :column_name"
        ),
        {"table_name": table_name.upper(), "column_name": column_name.upper()},
    ).mappings().first()
    return result is not None


def create_tables(connection: Connection) -> list[str]:
    """Create missing tables and add missing upgrade columns.

    Args:
        connection: Active HANA connection.

    Returns:
        Names of the tables that were created (empty when all existed).
    """
    schema = current_schema(connection)
    created: list[str] = []
    for table_name, statement in DDL_STATEMENTS:
        if not table_exists(connection, table_name):
            connection.execute(text(statement))
            created.append(table_name)
            logger.info("Created HANA table %s in schema %s", table_name, schema)
    for table_name, column_name, column_type in COLUMN_UPGRADES:
        if table_exists(connection, table_name) and not column_exists(connection, table_name, column_name):
            connection.execute(text(f"ALTER TABLE {table_name} ADD ({column_name} {column_type})"))
            logger.info("Added column %s.%s in schema %s", table_name, column_name, schema)
    return created


def ensure_schema(connection: Connection) -> None:
    """Run :func:`create_tables` once per process.

    Args:
        connection: Active HANA connection.
    """
    global _checked
    if _checked:
        return
    with _lock:
        if _checked:
            return
        create_tables(connection)
        _checked = True


def schema_checked() -> bool:
    """Return True once the tables were checked in this process."""
    return _checked


def reset_schema_check() -> None:
    """Forget that the tables were checked (used by tests)."""
    global _checked
    with _lock:
        _checked = False
