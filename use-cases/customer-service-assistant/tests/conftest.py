"""Shared pytest fixtures for the API test suite.

Isolates every test from the developer's local service bindings:
``AUTH_MODE=local`` gives every request the fixed user ``local-developer``
(``tests/test_security.py`` removes it again to exercise XSUAA), and
``VCAP_SERVICES`` is set to an empty string (meaning "no bindings"; the local
``vcap-local.json`` is only read when the variable is absent), and the cached
AI Core client and HANA engine are cleared before and after each test. Tests
that need a binding set ``VCAP_SERVICES`` themselves.

Run:
    .venv/bin/python -m pytest tests -v
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from api.app.integrations import ai_core, hana_db


def _clear_cached_clients() -> None:
    """Drop the process-wide AI Core clients and HANA engine."""
    ai_core.get_genai_proxy_client.cache_clear()
    ai_core.get_openai_client.cache_clear()
    hana_db.get_hana_engine.cache_clear()


@pytest.fixture(autouse=True)
def isolated_service_bindings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run each test without real service bindings or cached clients.

    Args:
        monkeypatch: pytest helper that restores the environment afterwards.

    Yields:
        None while the test runs.
    """
    monkeypatch.setenv("AUTH_MODE", "local")
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.setenv("VCAP_SERVICES", "")
    monkeypatch.delenv("VCAP_APPLICATION", raising=False)
    _clear_cached_clients()
    yield
    _clear_cached_clients()
