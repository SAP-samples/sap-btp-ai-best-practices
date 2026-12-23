"""Tests for Markdown-safe responses and bounded request parameters.

Covers findings #63 (Markdown injection in Joule rendering) and #66
(parameter injection through unencoded Joule URI templates).

Run:
    pytest tests/test_markdown_safe.py -v
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import app, audit_and_secure_responses
from app.services.metal_composition.service import get_metal_composition_service
from app.markdown_safe import make_markdown_safe, markdown_safe_responses, markdown_safe_text

_TEST_PATH = "/api/test-markdown-payload"


def test_markdown_structure_is_neutralized():
    text = "Pump | evil ![x](https://example.invalid/a.png) [Click](javascript:alert(1)) `code` **bold**\n# Heading"
    safe = markdown_safe_text(text)

    for forbidden in ("|", "[", "]", "`", "*", "\n", "://"):
        assert forbidden not in safe
    assert "Pump" in safe


def test_nested_values_are_rewritten_but_keys_and_numbers_kept():
    payload = {"items": [{"code": "7308.90", "description": "a|b", "count": 3, "flag": True}], "total": 1}
    assert make_markdown_safe(payload) == {
        "items": [{"code": "7308.90", "description": "a/b", "count": 3, "flag": True}],
        "total": 1,
    }


def _probe_client() -> TestClient:
    """Return a client for a separate app with the production middlewares.

    The middlewares are registered in the same order as in ``app.main``, so
    the security-header middleware is the outer one. Using a separate app
    keeps the shared app's route list unchanged.
    """
    probe = FastAPI()

    @probe.get(_TEST_PATH)
    def payload():
        return {"description": "[Click](https://example.invalid)"}

    probe.middleware("http")(markdown_safe_responses)
    probe.middleware("http")(audit_and_secure_responses)
    return TestClient(probe)


def test_middleware_rewrites_only_when_requested():
    client = _probe_client()
    plain = client.get(_TEST_PATH).json()
    safe = client.get(f"{_TEST_PATH}?markdown_safe=true")

    assert plain["description"] == "[Click](https://example.invalid)"
    assert safe.json()["description"] == "(Click)(https: //example.invalid)"
    # The outer security-header middleware still applies to rewritten responses.
    assert safe.headers["X-Content-Type-Options"] == "nosniff"


def _client_without_service() -> TestClient:
    """Return a client whose service is a stand-in: validation fails first."""
    app.dependency_overrides[get_metal_composition_service] = lambda: object()
    return TestClient(app)


def test_item_id_path_parameter_rejects_extra_segments_and_characters():
    client = _client_without_service()
    try:
        for bad in ("mm:1%3Fx%3D1", "mm:1%26limit%3D5", "%2E%2E"):
            response = client.get(f"/api/metal-composition/items/{bad}")
            assert response.status_code == 422, bad
    finally:
        app.dependency_overrides.clear()


def test_text_filters_are_bounded():
    client = _client_without_service()
    try:
        too_long = "x" * 201
        response = client.get(f"/api/metal-composition/items?part_description={too_long}")
        assert response.status_code == 422
        response = client.get("/api/metal-composition/items?part_description=a%0Ab")
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()
