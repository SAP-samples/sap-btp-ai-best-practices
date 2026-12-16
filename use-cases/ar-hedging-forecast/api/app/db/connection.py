"""Database engine and connection pool for SAP HANA (plus SQLite for offline unit tests).

Reads SAP HANA credentials exclusively from environment variables (loaded from
``api/.env`` in local dev or Cloud Foundry env vars in BTP):
``HANA_ADDRESS``, ``HANA_PORT``, ``HANA_USER``, ``HANA_PASSWORD``,
``HANA_ENCRYPT``, and optional ``HANA_SCHEMA``.

When ``TEST_DATABASE_URL`` is explicitly set (pytest only), an isolated SQLite
engine is used so unit tests can exercise repository logic offline. Inside
pytest a missing ``TEST_DATABASE_URL`` is an error: tests delete and rewrite
tables, so they must never open a HANA connection.
"""

from __future__ import annotations

import logging
import os
from threading import Lock
from typing import Any, Dict, Mapping, Optional

from dotenv import load_dotenv
from sqlalchemy import URL, Engine, create_engine, text

logger = logging.getLogger(__name__)

_engine: Optional[Engine] = None
_engine_lock = Lock()


def is_sqlite_engine(engine: Engine) -> bool:
    """Return True when the active SQLAlchemy engine uses SQLite (tests only)."""
    return engine.dialect.name.lower() == "sqlite"


def get_configured_schema() -> str:
    """Return optional HANA_SCHEMA from environment (empty means login default)."""
    return (os.getenv("HANA_SCHEMA") or "").strip()


def refuse_hana_inside_pytest() -> None:
    """Stop any attempt to open a SAP HANA connection from a test run.

    pytest exports ``PYTEST_VERSION`` for the whole session (collection and
    fixtures included) and ``PYTEST_CURRENT_TEST`` while a test runs. Child
    processes inherit both, so a script started by a test is covered too.

    Raises:
        RuntimeError: when the process runs under pytest.
    """
    if os.getenv("PYTEST_VERSION") or os.getenv("PYTEST_CURRENT_TEST"):
        raise RuntimeError(
            "Refusing to connect to SAP HANA from pytest. "
            "Set TEST_DATABASE_URL to an isolated SQLite database."
        )


def reset_engine() -> None:
    """Dispose and clear the cached engine (used by tests)."""
    global _engine
    with _engine_lock:
        if _engine is not None:
            _engine.dispose()
            _engine = None


def get_engine() -> Engine:
    """Return the process-wide SQLAlchemy engine (SAP HANA in runtime)."""
    global _engine
    if _engine is not None:
        return _engine

    with _engine_lock:
        if _engine is not None:
            return _engine

        load_dotenv()

        test_db_url = (os.getenv("TEST_DATABASE_URL") or "").strip()
        if test_db_url:
            logger.info("Using TEST_DATABASE_URL for isolated test run")
            _engine = create_engine(test_db_url, future=True)
            return _engine

        refuse_hana_inside_pytest()

        address = os.getenv("HANA_ADDRESS")
        port = os.getenv("HANA_PORT")
        user = os.getenv("HANA_USER")
        password = os.getenv("HANA_PASSWORD")
        encrypt = os.getenv("HANA_ENCRYPT", "True").lower() == "true"
        schema = get_configured_schema()

        if not all([address, port, user, password]):
            raise RuntimeError(
                "SAP HANA credentials are missing (HANA_ADDRESS, HANA_PORT, HANA_USER, HANA_PASSWORD)"
            )

        import sqlalchemy_hana  # noqa: F401 — registers the 'hana' SQLAlchemy dialect

        connection_url = URL.create(
            "hana",
            username=user,
            password=password,
            host=address,
            port=int(port),
            query={"encrypt": "true" if encrypt else "false"},
        )
        connect_args = {"currentSchema": schema} if schema else {}
        logger.info(
            "Initializing SAP HANA engine (host=%s, schema=%s)",
            address,
            schema or "default user schema",
        )
        _engine = create_engine(
            connection_url,
            connect_args=connect_args,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
            echo=False,
        )
        return _engine


def resolve_current_schema(conn) -> str:
    """Query the active HANA schema name via CURRENT_SCHEMA."""
    if is_sqlite_engine(conn.engine):
        return "main"
    schema = conn.execute(text("SELECT CURRENT_SCHEMA FROM DUMMY")).scalar()
    return str(schema or "").upper()


def row_to_dict(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize SQLAlchemy row mapping keys to lowercase strings.

    ``sqlalchemy-hana`` may expose column identifiers in uppercase or lowercase
    depending on quoting and dialect version; normalizing once prevents
    ``NoSuchColumnError`` / ``KeyError`` mismatches.
    """
    return {str(k).lower(): v for k, v in dict(row).items()}
