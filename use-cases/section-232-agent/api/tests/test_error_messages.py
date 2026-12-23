"""Tests for client-safe error messages and path hiding.

Covers findings #59 (raw exception text returned to clients), #53 (document
path error oracle) and #64 (absolute server paths in responses).

Run:
    pytest tests/test_error_messages.py -v
"""

from __future__ import annotations

import json
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.errors import client_error_message, is_client_safe
from app.main import unhandled_error_handler
from app.models.metal_composition import DocumentReference
from app.services.metal_composition.documents import (
    DOCUMENT_UNAVAILABLE_MESSAGE,
    DocumentValidationError,
    MetalCompositionDocumentStore,
)


def test_application_validation_messages_are_kept(tmp_path):
    store = MetalCompositionDocumentStore(tmp_path)
    with pytest.raises(DocumentValidationError) as raised:
        store.validate_paths(["missing.pdf"])
    assert is_client_safe(raised.value)
    assert client_error_message(raised.value, action="Upload") == DOCUMENT_UNAVAILABLE_MESSAGE


def test_library_errors_become_a_generic_message_with_an_error_id(caplog):
    try:
        json.loads("{not json")
    except ValueError as exc:
        library_error = exc

    with caplog.at_level(logging.ERROR, logger="app.errors"):
        message = client_error_message(library_error, action="Classification")

    assert "Expecting property name" not in message
    assert message.startswith("Classification failed (JSONDecodeError, error id ")
    error_id = message.split("error id ")[1].split(")")[0]
    assert any(error_id in record.getMessage() for record in caplog.records)


def test_non_validation_errors_from_the_app_are_generic():
    message = client_error_message(RuntimeError("SELECT * FROM SECRET_TABLE"), action="Refresh")
    assert "SECRET_TABLE" not in message


def test_unhandled_errors_answer_500_with_error_id_only():
    # A separate app with the production handler, so the shared app's route
    # list (checked by the security sweeps) is not changed.
    probe = FastAPI()
    probe.add_exception_handler(Exception, unhandled_error_handler)

    @probe.get("/api/test-unhandled-error")
    def boom():
        raise RuntimeError("hdbcli: connection to 10.0.0.5:30015 failed for user TECH_USER")

    response = TestClient(probe, raise_server_exceptions=False).get("/api/test-unhandled-error")

    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "Internal server error."
    assert body["error_id"] == response.headers["X-Error-Id"]
    assert "TECH_USER" not in response.text


def test_document_errors_do_not_reveal_paths_or_existence(tmp_path):
    store = MetalCompositionDocumentStore(tmp_path / "uploads")
    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"%PDF-1.4")

    messages = set()
    for candidate in (str(outside), str(tmp_path / "absent.pdf"), "../secret.pdf", "x/notes.txt"):
        with pytest.raises(DocumentValidationError) as raised:
            store.validate_paths([candidate])
        messages.add(str(raised.value))

    # The same message for an existing file outside the root and a missing one.
    assert messages == {DOCUMENT_UNAVAILABLE_MESSAGE}


def test_relative_paths_are_accepted_and_responses_omit_the_absolute_path(tmp_path):
    store = MetalCompositionDocumentStore(tmp_path)
    saved = store.save_uploaded_pdf(dataset_scope="mm", item_id="mm:1", filename="a.pdf", content=b"%PDF-1.4 a")

    [validated] = store.validate_paths([saved.relative_path], dataset_scope="mm", item_id="mm:1")

    assert validated.relative_path == "mm/mm:1/a.pdf"
    dumped = validated.model_dump(mode="json")
    assert "path" not in dumped
    assert str(tmp_path) not in json.dumps(dumped)
    assert isinstance(DocumentReference.model_fields["path"].exclude, bool)
