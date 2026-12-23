"""Tests for starting the API on a HANA instance without a Material Master yet.

On a new HANA instance the serving table does not exist until the first
Material Master upload. The API must then start with an empty item list
(so the Settings page can load the data), while real HANA problems such as a
failed login still stop startup.

Run:
    pytest tests/test_empty_hana_startup.py -v
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.metal_composition import serving_store as serving_store_module
from app.services.metal_composition.config import MetalCompositionSettings
from app.services.metal_composition.section_232_sources import InMemorySection232SourceStore
from app.services.metal_composition.serving_store import (
    HanaServingStore,
    ServingTableNotLoadedError,
    build_empty_serving_store,
    load_serving_store,
)
from app.services.metal_composition.service import MetalCompositionService, get_metal_composition_service
from app.services.metal_composition.ui_state import InMemoryMetalCompositionUIStateStore
from app.utils.hana import HANAConnection

ROOT = Path(__file__).resolve().parents[2]


def _settings(tmp_path: Path) -> MetalCompositionSettings:
    """Return HANA-mode settings whose cache directory is ``tmp_path``."""
    return MetalCompositionSettings(
        workbook_path=ROOT / "data" / "Material Master.xlsb",
        api_env_path=ROOT / "api" / ".env",
        cache_dir=tmp_path,
        data_source="hana",
        prewarm_on_startup=False,
        diagram_page_routing_enabled=False,
    )


class _FakeCursor:
    """DB-API cursor stand-in that answers the catalog lookup with ``count``."""

    def __init__(self, count: int, error: Exception | None = None) -> None:
        self.count = count
        self.error = error
        self.statements: list[str] = []

    def execute(self, sql, params=None):
        """Record the statement, or raise the configured error."""
        if self.error is not None:
            raise self.error
        self.statements.append(sql)

    def fetchone(self):
        """Return the configured ``COUNT(*)`` result."""
        return (self.count,)


def _connection_with_cursor(cursor: _FakeCursor) -> HANAConnection:
    """Return a ``HANAConnection`` whose ``cursor()`` yields ``cursor``."""
    connection = HANAConnection.__new__(HANAConnection)

    @contextmanager
    def fake_cursor():
        yield cursor

    connection.cursor = fake_cursor  # type: ignore[method-assign]
    return connection


class _FakeHanaConnection:
    """Serving-table connection stand-in for ``HanaServingStore``."""

    def __init__(self, *, has_table: bool, frame: pd.DataFrame | None = None, error: Exception | None = None):
        self.has_table = has_table
        self.frame = frame if frame is not None else pd.DataFrame()
        self.error = error

    def catalog_has_table(self, table, *, schema=None):
        """Return the configured presence, or raise the configured error."""
        if self.error is not None:
            raise self.error
        return self.has_table

    def fetch_dataframe(self, table, *, schema=None):
        """Return the configured rows."""
        return self.frame

    def disconnect(self):
        """Nothing to close."""


def _hana_store(settings, connection) -> HanaServingStore:
    """Return a ``HanaServingStore`` that uses ``connection``."""
    store = HanaServingStore.__new__(HanaServingStore)
    store.settings = settings
    store.connection = connection
    return store


def test_catalog_has_table_reads_the_catalog():
    cursor = _FakeCursor(count=1)
    assert _connection_with_cursor(cursor).catalog_has_table("SERVING", schema="APP") is True
    assert "SYS.TABLES" in cursor.statements[0]

    assert _connection_with_cursor(_FakeCursor(count=0)).catalog_has_table("SERVING") is False


def test_catalog_has_table_lets_login_errors_through():
    # table_exists() would answer False here; the catalog check must not.
    cursor = _FakeCursor(count=0, error=RuntimeError("authentication failed"))
    with pytest.raises(RuntimeError, match="authentication failed"):
        _connection_with_cursor(cursor).catalog_has_table("SERVING")


def test_missing_serving_table_raises_not_loaded(tmp_path):
    store = _hana_store(_settings(tmp_path), _FakeHanaConnection(has_table=False))
    with pytest.raises(ServingTableNotLoadedError, match="does not exist"):
        store.load()


def test_empty_serving_table_raises_not_loaded(tmp_path):
    store = _hana_store(_settings(tmp_path), _FakeHanaConnection(has_table=True))
    with pytest.raises(ServingTableNotLoadedError, match="no rows"):
        store.load()


def test_login_error_is_not_read_as_empty_workspace(tmp_path):
    store = _hana_store(
        _settings(tmp_path),
        _FakeHanaConnection(has_table=False, error=RuntimeError("authentication failed")),
    )
    with pytest.raises(RuntimeError, match="authentication failed") as excinfo:
        store.load()
    assert not isinstance(excinfo.value, ServingTableNotLoadedError)


def test_load_serving_store_starts_empty_when_table_is_missing(tmp_path, monkeypatch):
    def missing_table(_settings):
        raise ServingTableNotLoadedError("HANA serving table X does not exist in schema Y.")

    def snapshot_must_not_be_read(_settings):
        raise AssertionError("an empty HANA workspace must not fall back to a local snapshot")

    monkeypatch.setattr(serving_store_module, "_load_from_hana", missing_table)
    monkeypatch.setattr(serving_store_module, "_load_from_snapshot", snapshot_must_not_be_read)

    result = load_serving_store(_settings(tmp_path))

    assert result.loaded_from == "hana_empty"
    assert result.store.source_df.empty
    assert result.store.metadata["serving_table_loaded"] is False
    assert result.startup_timing["substeps"]["load_hana"]["status"] == "empty"


def test_load_serving_store_still_fails_on_login_error(tmp_path, monkeypatch):
    def login_failed(_settings):
        raise RuntimeError("authentication failed")

    monkeypatch.setattr(serving_store_module, "_load_from_hana", login_failed)

    with pytest.raises(RuntimeError, match="Unable to load metal composition serving store"):
        load_serving_store(_settings(tmp_path))


class _NoWorkflowRunner:
    """Workflow runner stand-in; no classification runs in these tests."""

    section_232_source_store = None


@pytest.fixture
def empty_service(tmp_path):
    """Serve the API with a service built on the empty serving store."""
    service = MetalCompositionService(
        serving_store=build_empty_serving_store(metadata={"source": "hana", "serving_table_loaded": False}),
        workflow_runner=_NoWorkflowRunner(),
        settings=_settings(tmp_path),
        ui_state_store=InMemoryMetalCompositionUIStateStore(),
        section_232_source_store=InMemorySection232SourceStore(),
    )
    app.dependency_overrides[get_metal_composition_service] = lambda: service
    try:
        yield service
    finally:
        app.dependency_overrides.pop(get_metal_composition_service, None)


def test_service_with_empty_store_lists_no_items(empty_service):
    listing = empty_service.list_items()
    assert listing.total == 0
    assert listing.items == []


def test_read_routes_answer_without_server_errors_on_an_empty_workspace(empty_service):
    # Every GET route without path parameters is what the UI calls on its
    # first pages (items, filters, stats, settings, sources). None of them may
    # fail with a 5xx just because no Material Master is loaded yet.
    paths = [
        path
        for path, operations in app.openapi()["paths"].items()
        if "get" in operations and "{" not in path and path.startswith("/api")
    ]
    assert len(paths) >= 5
    client = TestClient(app)
    failures = {path: client.get(path).status_code for path in paths}
    assert {path: code for path, code in failures.items() if code >= 500} == {}


def test_item_detail_on_an_empty_workspace_is_not_found(empty_service):
    response = TestClient(app).get("/api/metal-composition/items/mm:1")
    assert response.status_code == 404
