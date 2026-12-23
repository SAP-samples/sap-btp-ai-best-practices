"""Integrity tests for item PDF storage and assignment.

Covers finding #70 (a re-upload overwrote evidence in place and two uploads
could drop each other's assignment) and the server half of finding #68
(documents of another item could be assigned).

Run:
    pytest tests/test_document_store_integrity.py -v
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from test_job_ownership_guard import _RecordingSQLiteConnection

from app.services.metal_composition import documents as documents_module
from app.services.metal_composition.config import MetalCompositionSettings
from app.services.metal_composition.documents import (
    DocumentValidationError,
    MetalCompositionDocumentStore,
)
from app.services.metal_composition.ui_state import (
    DocumentAssignmentLimitError,
    InMemoryMetalCompositionUIStateStore,
    MetalCompositionUIStateStore,
    StoredDocumentReference,
)

PDF_A = b"%PDF-1.4 first version"
PDF_B = b"%PDF-1.4 second version"


def _save(store: MetalCompositionDocumentStore, content: bytes, item_id: str = "mm:1"):
    return store.save_uploaded_pdf(dataset_scope="mm", item_id=item_id, filename="drawing.pdf", content=content)


def test_reupload_with_other_content_keeps_the_original_file(tmp_path):
    store = MetalCompositionDocumentStore(tmp_path)
    first = _save(store, PDF_A)
    second = _save(store, PDF_B)

    assert first.path != second.path
    assert Path(first.path).read_bytes() == PDF_A
    assert Path(second.path).read_bytes() == PDF_B
    assert Path(second.path).name.startswith("drawing-")


def test_reupload_with_same_content_reuses_the_file(tmp_path):
    store = MetalCompositionDocumentStore(tmp_path)
    assert _save(store, PDF_A).path == _save(store, PDF_A).path


def test_failed_write_leaves_no_partial_file(tmp_path, monkeypatch):
    store = MetalCompositionDocumentStore(tmp_path)

    def fail_replace(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(documents_module.os, "replace", fail_replace)
    with pytest.raises(OSError):
        _save(store, PDF_A)

    item_dir = tmp_path / "mm" / "mm:1"
    assert list(item_dir.iterdir()) == []


def test_paths_of_another_item_are_rejected(tmp_path):
    store = MetalCompositionDocumentStore(tmp_path)
    own = _save(store, PDF_A, item_id="mm:1")
    other = _save(store, PDF_B, item_id="mm:2")

    assert store.validate_paths([own.path], dataset_scope="mm", item_id="mm:1")
    with pytest.raises(DocumentValidationError):
        store.validate_paths([other.path], dataset_scope="mm", item_id="mm:1")


def _ref(index: int) -> StoredDocumentReference:
    return StoredDocumentReference(source="uploaded", relative_path=f"mm/mm:1/doc-{index}.pdf")


def test_in_memory_concurrent_appends_keep_every_document():
    store = InMemoryMetalCompositionUIStateStore()
    threads = [
        threading.Thread(
            target=store.append_document_assignment,
            args=("mm:1",),
            kwargs={"dataset_scope": "mm", "document_ref": _ref(index), "max_documents": 50},
        )
        for index in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(store.get_document_assignments("mm:1", dataset_scope="mm")) == 20


def test_append_is_idempotent_and_enforces_the_limit():
    store = InMemoryMetalCompositionUIStateStore()
    store.append_document_assignment("mm:1", dataset_scope="mm", document_ref=_ref(1), max_documents=2)
    store.append_document_assignment("mm:1", dataset_scope="mm", document_ref=_ref(1), max_documents=2)
    store.append_document_assignment("mm:1", dataset_scope="mm", document_ref=_ref(2), max_documents=2)

    assert len(store.get_document_assignments("mm:1", dataset_scope="mm")) == 2
    with pytest.raises(DocumentAssignmentLimitError):
        store.append_document_assignment("mm:1", dataset_scope="mm", document_ref=_ref(3), max_documents=2)


def test_hana_append_locks_rows_inside_the_write_transaction():
    connection = _RecordingSQLiteConnection()
    settings = MetalCompositionSettings(workbook_path=Path("/tmp/unused.xlsb"), api_env_path=Path("/tmp/api.env"))
    store = MetalCompositionUIStateStore(settings, connection=connection)

    store.append_document_assignment("mm:1", dataset_scope="mm", document_ref=_ref(1), max_documents=5)
    refs = store.append_document_assignment("mm:1", dataset_scope="mm", document_ref=_ref(2), max_documents=5)

    assert [ref.relative_path for ref in refs] == [_ref(1).relative_path, _ref(2).relative_path]
    assert connection.locked_reads == [1, 1]
