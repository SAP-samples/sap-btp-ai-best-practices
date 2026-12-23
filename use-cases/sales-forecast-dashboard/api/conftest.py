"""Shared pytest configuration for every API test (app/**/test_*.py and tests/).

Isolates the tests from the developer's machine:

* ``VCAP_SERVICES=""`` means "no service bindings", so the gitignored
  ``vcap-local.json`` is never read and results do not depend on whether it
  exists. Tests that need a binding set ``VCAP_SERVICES`` themselves.
* The cached Gen AI Hub proxy client is cleared, so a client built in one
  test never leaks into the next.

Run all tests:
    cd api && ../.venv/bin/python -m pytest -q
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def isolate_service_bindings(monkeypatch):
    """Hide local bindings and reset cached clients around each test.

    Args:
        monkeypatch: pytest fixture used to set environment variables.

    Yields:
        None: the test runs between setup and cleanup.
    """
    monkeypatch.setenv("VCAP_SERVICES", "")
    monkeypatch.delenv("APP_ENV", raising=False)
    try:
        from app.integrations.ai_core import get_genai_proxy_client
    except ImportError:
        get_genai_proxy_client = None
    if get_genai_proxy_client is not None:
        get_genai_proxy_client.cache_clear()
    yield
    if get_genai_proxy_client is not None:
        get_genai_proxy_client.cache_clear()
