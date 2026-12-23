"""Shared pytest setup for the API tests.

* Puts ``api/`` on ``sys.path`` so tests import ``app.*``.
* Disables service prewarming and forces the workbook data source.
* Runs every test in ``AUTH_MODE=local`` (fixed user ``local-developer``)
  outside production; ``tests/test_security.py`` removes it again to exercise
  real XSUAA token validation.
* Isolates every test from the developer's credentials: ``VCAP_SERVICES`` is
  set to an empty value (meaning "no bindings"; ``vcap-local.json`` is only
  read when the variable is absent) and the cached AI Core clients are
  cleared. Tests that need a binding set ``VCAP_SERVICES`` themselves.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
API_ROOT = ROOT / "api"

if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

os.environ.setdefault("METAL_COMPOSITION_PREWARM_ON_STARTUP", "false")
os.environ.setdefault("METAL_COMPOSITION_DATA_SOURCE", "workbook")


@pytest.fixture(autouse=True)
def _isolate_service_bindings(monkeypatch: pytest.MonkeyPatch):
    """Hide local bindings and reset cached AI Core clients around each test."""
    from app import rate_limit
    from app.integrations import ai_core
    from app.services.metal_composition import limits

    monkeypatch.setenv("VCAP_SERVICES", "")
    # Rate limits are exercised by tests/test_rate_limit.py; keep them out of
    # the way of functional tests that call LLM routes many times.
    monkeypatch.setenv("METAL_COMPOSITION_RATE_LIMIT_LLM_PER_MINUTE", "100000")
    monkeypatch.setenv("METAL_COMPOSITION_RATE_LIMIT_UPLOADS_PER_MINUTE", "100000")
    monkeypatch.setenv("METAL_COMPOSITION_RATE_LIMIT_LLM_PER_DAY", "100000")
    limits.get_resource_limits.cache_clear()
    rate_limit.LIMITER.reset()
    monkeypatch.setenv("AUTH_MODE", "local")
    monkeypatch.delenv("APP_ENV", raising=False)
    ai_core.get_genai_proxy_client.cache_clear()
    ai_core.get_openai_client.cache_clear()
    yield
    limits.get_resource_limits.cache_clear()
    rate_limit.LIMITER.reset()
    ai_core.get_genai_proxy_client.cache_clear()
    ai_core.get_openai_client.cache_clear()
