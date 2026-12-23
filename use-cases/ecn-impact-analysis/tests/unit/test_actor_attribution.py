"""State changes are attributed to the validated caller, never to a client header.

Covers the review route (ACTOR_ID) and the write-audit middleware in
``app.main`` that logs one ``security_event action=api_write`` line per
POST/PUT/PATCH/DELETE call.

Run:
    PYTHONPATH=api .venv/bin/python -m pytest -q tests/unit/test_actor_attribution.py
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

ECN_ID = "11111111-1111-4111-8111-111111111111"


def _review_client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, list[dict]]:
    """Build an app whose review write path only records its keyword arguments.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        Test client and the list of recorded ``record_review`` keyword arguments.
    """
    calls: list[dict] = []

    def fake_record_review(_snapshots, _workspace, _ecn_row_id, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr("app.routers.workspace_actions.record_review", fake_record_review)
    services = SimpleNamespace(snapshot_service=object(), workspace_repository=object())

    @asynccontextmanager
    async def lifespan(_app):
        """Yield the minimal review services."""
        yield services

    return TestClient(create_app(service_lifespan_factory=lifespan)), calls


def _review_body() -> dict:
    """Return a valid review submission."""
    return {
        "request_id": str(uuid4()),
        "reviewer": "Reviewer Name",
        "outcome": "CHANGES_REQUESTED",
        "comments": "Check the supplier.",
        "evidence_hash": "a" * 64,
        "snapshot_version": "v1",
    }


def test_review_actor_is_the_validated_user_not_a_client_header(monkeypatch) -> None:
    """A spoofed identity header is ignored; ACTOR_ID is the validated user id."""
    client, calls = _review_client(monkeypatch)
    with client:
        response = client.post(
            f"/api/ecns/{ECN_ID}/reviews",
            json=_review_body(),
            headers={"X-User-Id": "someone-else", "X-API-Key": "old-shared-key"},
        )
    assert response.status_code == 201, response.text
    assert calls[0]["actor"] == "local-developer"


def test_writes_are_logged_as_security_events_without_bodies(monkeypatch, caplog) -> None:
    """Each write logs user, method, path and status, but never the request body."""
    client, _ = _review_client(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app.main"), client:
        client.post(f"/api/ecns/{ECN_ID}/reviews", json=_review_body())
        client.get("/api/health")
    lines = [record.getMessage() for record in caplog.records if "security_event" in record.getMessage()]
    assert lines == [
        f"security_event action=api_write user=local-developer method=POST "
        f"path=/api/ecns/{ECN_ID}/reviews status=201"
    ]
    assert "Check the supplier." not in caplog.text
