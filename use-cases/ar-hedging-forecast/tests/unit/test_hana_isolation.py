"""Tests that no test run can open a SAP HANA connection.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_hana_isolation.py -q
"""

from __future__ import annotations

import pytest

from app.agent import memory
from app.db.connection import get_engine, is_sqlite_engine, reset_engine
from app.utils.hana import HANAConnection


@pytest.fixture
def fake_hana_credentials(monkeypatch):
    """Set complete but unusable HANA credentials, so only the guard can stop the connection."""
    for name, value in {
        "HANA_ADDRESS": "hana.invalid",
        "HANA_PORT": "443",
        "HANA_USER": "nobody",
        "HANA_PASSWORD": "nothing",
    }.items():
        monkeypatch.setenv(name, value)


def test_every_test_gets_sqlite_without_asking():
    """The autouse fixture alone is enough to stay on SQLite."""
    assert is_sqlite_engine(get_engine())


def test_engine_refuses_hana_when_test_database_url_is_missing(monkeypatch, fake_hana_credentials):
    """A test that loses TEST_DATABASE_URL gets an error instead of HANA."""
    monkeypatch.delenv("TEST_DATABASE_URL")
    reset_engine()
    with pytest.raises(RuntimeError, match="Refusing to connect to SAP HANA from pytest"):
        get_engine()


def test_agent_memory_refuses_hana(fake_hana_credentials):
    """The chat memory has its own HANA connection and must refuse it too."""
    with pytest.raises(RuntimeError, match="Refusing to connect to SAP HANA from pytest"):
        memory._hana_connection()


def test_legacy_connection_helper_refuses_hana(fake_hana_credentials):
    """The helper in app/utils/hana.py must refuse the connection too."""
    with pytest.raises(RuntimeError, match="Refusing to connect to SAP HANA from pytest"):
        HANAConnection().connect()
