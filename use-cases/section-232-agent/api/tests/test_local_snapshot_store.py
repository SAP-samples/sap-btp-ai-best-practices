"""Tests for the atomic, Parquet-only local serving-store snapshot.

Covers findings #44 (snapshot files of different saves mixed by a crash or a
concurrent save) and #47 (pickle snapshots loaded from the cache directory).

Run:
    pytest tests/test_local_snapshot_store.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.services.metal_composition.config import MetalCompositionSettings
from app.services.metal_composition.serving_store import LocalSnapshotStore, ServingStore

ROOT = Path(__file__).resolve().parents[2]


def _settings(cache_dir: Path) -> MetalCompositionSettings:
    """Return settings that point the snapshot store at ``cache_dir``."""
    return MetalCompositionSettings(
        workbook_path=ROOT / "data" / "Material Master.xlsb",
        api_env_path=ROOT / "api" / ".env",
        cache_dir=cache_dir,
        prewarm_on_startup=False,
        diagram_page_routing_enabled=False,
    )


def _store(product_code: str, row_id: int) -> ServingStore:
    """Build a one-row serving store for ``product_code``."""
    source_df = pd.DataFrame(
        [
            {
                "source_row_id": row_id,
                "normalized_product_code": product_code.lower(),
                "Product code": product_code,
                "Part description": "Housing",
                "Total Weight (Gram)": 42.0,
            }
        ]
    )
    prepared_df = pd.DataFrame([{"source_row_id": row_id, "feature": 1.0}])
    return ServingStore(source_df=source_df, prepared_df=prepared_df, metadata={"source": "test"})


def _current_generation(cache_dir: Path) -> str:
    """Return the generation name stored in the pointer file."""
    return json.loads((cache_dir / "snapshot_current.json").read_text())["generation"]


def test_save_and_load_round_trip(tmp_path):
    store = LocalSnapshotStore(_settings(tmp_path))
    store.save(_store("PC-1", 1))

    loaded = store.load()

    assert loaded.source_df["Product code"].tolist() == ["PC-1"]
    assert loaded.metadata["snapshot_format"] == "parquet"
    assert loaded.metadata["snapshot_generation"] == _current_generation(tmp_path)


def test_failed_save_keeps_previous_generation(tmp_path, monkeypatch):
    store = LocalSnapshotStore(_settings(tmp_path))
    store.save(_store("PC-1", 1))
    previous = _current_generation(tmp_path)

    original = pd.DataFrame.to_parquet
    calls = {"count": 0}

    def fail_on_second_file(self, path, *args, **kwargs):
        """Write the source frame, then fail like a crash mid-save."""
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("disk full")
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_on_second_file)
    with pytest.raises(OSError):
        store.save(_store("PC-2", 2))
    monkeypatch.undo()

    assert _current_generation(tmp_path) == previous
    loaded = store.load()
    # Source and prepared frames still come from the same, earlier save.
    assert loaded.source_df["Product code"].tolist() == ["PC-1"]
    assert loaded.prepared_df["source_row_id"].tolist() == [1]
    assert not any(p.name.startswith(".staging-") for p in (tmp_path / "snapshots").iterdir())


def test_old_generations_are_pruned(tmp_path):
    store = LocalSnapshotStore(_settings(tmp_path))
    for index in range(4):
        store.save(_store(f"PC-{index}", index))

    generations = [p.name for p in (tmp_path / "snapshots").iterdir()]

    # The current generation plus the one before it.
    assert len(generations) == 2
    assert _current_generation(tmp_path) in generations
    assert store.load().source_df["Product code"].tolist() == ["PC-3"]


def test_pickle_files_are_ignored_and_removed_on_save(tmp_path):
    pickle_path = tmp_path / "source_lookup.pkl"
    _store("PC-X", 9).source_df.to_pickle(pickle_path)
    store = LocalSnapshotStore(_settings(tmp_path))

    with pytest.raises(FileNotFoundError):
        store.load()

    store.save(_store("PC-1", 1))
    assert not pickle_path.exists()


def test_legacy_flat_parquet_files_are_still_read(tmp_path):
    legacy = _store("PC-L", 5)
    legacy.source_df.to_parquet(tmp_path / "source_lookup.parquet", index=False)
    legacy.prepared_df.to_parquet(tmp_path / "prepared_features.parquet", index=False)

    loaded = LocalSnapshotStore(_settings(tmp_path)).load()

    assert loaded.source_df["Product code"].tolist() == ["PC-L"]


def test_pointer_with_unsafe_generation_is_rejected(tmp_path):
    (tmp_path / "snapshot_current.json").write_text(json.dumps({"generation": "../../etc"}))

    with pytest.raises(FileNotFoundError):
        LocalSnapshotStore(_settings(tmp_path)).load()
