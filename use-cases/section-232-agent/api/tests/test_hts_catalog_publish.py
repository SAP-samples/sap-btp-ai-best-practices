"""Tests for publishing HTS catalog CSVs (source files plus compiled tables).

The CLI ``api/scripts/refresh_hts_hana_catalog.py`` must store the CSVs as
managed sources, not only the compiled tables; otherwise the next Settings
upload of one chapter would rebuild the catalog from that chapter alone.

Run:
    pytest tests/test_hts_catalog_publish.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.metal_composition import hts_catalog_publish
from app.services.metal_composition.config import MetalCompositionSettings
from app.services.metal_composition.hts_catalog_publish import (
    publish_hts_catalog_sources,
    read_hts_catalog_directory,
)
from app.services.metal_composition.hts_catalog_sources import InMemoryHTSCatalogSourceStore

ROOT = Path(__file__).resolve().parents[2]

CHAPTER_HEADER = (
    "HTS Number,Indent,Description,Unit of Quantity,General Rate of Duty,"
    "Special Rate of Duty,Column 2 Rate of Duty,Quota Quantity,Additional Duties\n"
)
CODE_MAP_TEXT = "source_code,target_code,mapping_type,source_basis,effective_note\n"


def _chapter_text(code: str, description: str) -> str:
    """Return a one-row chapter CSV for ``code``."""
    return CHAPTER_HEADER + f'"{code}","0","{description}","","","","","",""\n'


def _settings(seed_dir: Path) -> MetalCompositionSettings:
    """Return settings whose HTS seed directory is ``seed_dir``."""
    return MetalCompositionSettings(
        workbook_path=ROOT / "data" / "Material Master.xlsb",
        api_env_path=ROOT / "api" / ".env",
        hts_catalog_dir=seed_dir,
        hts_code_map_path=seed_dir / "hts_code_map.csv",
        prewarm_on_startup=False,
        diagram_page_routing_enabled=False,
    )


@pytest.fixture
def capture_refresh(monkeypatch):
    """Replace the HANA write with a recorder of the compiled source set."""
    calls: list[set[str]] = []

    def fake_refresh(settings, source_texts):
        calls.append(set(source_texts))
        return [], [], {"catalog_row_count": len(source_texts), "code_map_row_count": 0}

    monkeypatch.setattr(hts_catalog_publish, "refresh_hts_catalog_from_source_texts", fake_refresh)
    return calls


def test_read_directory_validates_and_normalizes(tmp_path):
    (tmp_path / "Chapter73.CSV").write_text(_chapter_text("7301", "Sheet piling"), encoding="utf-8")
    (tmp_path / "hts_code_map.csv").write_text(CODE_MAP_TEXT, encoding="utf-8")

    sources = read_hts_catalog_directory(tmp_path)

    assert [name for name, _ in sources] == ["chapter73.csv", "hts_code_map.csv"]


def test_read_directory_rejects_missing_columns(tmp_path):
    (tmp_path / "chapter73.csv").write_text("HTS Number,Description\n7301,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        read_hts_catalog_directory(tmp_path)


def test_read_directory_without_chapters_fails(tmp_path):
    with pytest.raises(ValueError, match="No chapter CSV files"):
        read_hts_catalog_directory(tmp_path)


def test_publish_stores_sources_and_compiles_the_full_set(tmp_path, capture_refresh):
    store = InMemoryHTSCatalogSourceStore()
    store.upsert_sources([("chapter72.csv", _chapter_text("7201", "Pig iron"))])

    result = publish_hts_catalog_sources(
        _settings(tmp_path),
        store,
        [("chapter73.csv", _chapter_text("7301", "Sheet piling"))],
    )

    # The stored chapter stays in the compiled catalog next to the new one.
    assert capture_refresh == [{"chapter72.csv", "chapter73.csv"}]
    assert set(store.get_source_texts()) == {"chapter72.csv", "chapter73.csv"}
    assert result.stored_file_count == 1
    assert store.get_refresh_state().last_refresh_status == "completed"


def test_publish_records_a_failed_refresh_and_stores_nothing(tmp_path, monkeypatch):
    def failing_refresh(settings, source_texts):
        raise RuntimeError("HANA unavailable at host x")

    monkeypatch.setattr(hts_catalog_publish, "refresh_hts_catalog_from_source_texts", failing_refresh)
    store = InMemoryHTSCatalogSourceStore()

    with pytest.raises(RuntimeError):
        publish_hts_catalog_sources(
            _settings(tmp_path), store, [("chapter73.csv", _chapter_text("7301", "Sheet piling"))]
        )

    state = store.get_refresh_state()
    assert state.last_refresh_status == "failed"
    assert "host x" not in (state.last_refresh_error or "")
    assert store.get_source_texts() == {}
