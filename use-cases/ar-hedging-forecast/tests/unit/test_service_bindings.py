"""Unit tests for AI Core credential discovery through service bindings.

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_service_bindings.py -q

All credentials below are fake fixtures; no network call is made.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from app.integrations import ai_core, local_bindings
from app.integrations.service_bindings import (
    BindingConfigurationError,
    get_aicore_credentials,
    get_service_credentials,
    is_aicore_bound,
)


def _aicore_entry(**overrides: Any) -> Dict[str, Any]:
    """Return a fake managed AI Core binding entry as CF puts it in VCAP_SERVICES."""
    entry: Dict[str, Any] = {
        "label": "aicore",
        "plan": "extended",
        "name": "some-aicore-instance",
        "binding_name": None,
        "tags": [],
        "credentials": {
            "clientid": "fake-client-id",
            "clientsecret": "fake-client-secret",
            "url": "https://auth.example.test",
            "serviceurls": {"AI_API_URL": "https://api.example.test"},
        },
    }
    entry.update(overrides)
    return entry


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test without bindings, CF markers or stale AI Core env vars."""
    for name in ("VCAP_SERVICES", "VCAP_APPLICATION", "APP_ENV", "AICORE_RESOURCE_GROUP"):
        monkeypatch.delenv(name, raising=False)
    ai_core.reset_ai_proxy_client()
    yield
    ai_core.reset_ai_proxy_client()


def _set_vcap(monkeypatch: pytest.MonkeyPatch, services: Dict[str, Any]) -> None:
    """Install a VCAP_SERVICES document in the environment."""
    monkeypatch.setenv("VCAP_SERVICES", json.dumps(services))


def test_managed_binding_maps_to_sdk_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_vcap(monkeypatch, {"aicore": [_aicore_entry()]})
    monkeypatch.setenv("AICORE_RESOURCE_GROUP", "rg-test")

    creds = get_aicore_credentials()

    assert creds.sdk_kwargs() == {
        "base_url": "https://api.example.test/v2",
        "auth_url": "https://auth.example.test/oauth/token",
        "client_id": "fake-client-id",
        "client_secret": "fake-client-secret",
        "resource_group": "rg-test",
    }
    # The secret must never appear in a repr (e.g. in logs).
    assert "fake-client-secret" not in repr(creds)


def test_resource_group_defaults_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_vcap(monkeypatch, {"aicore": [_aicore_entry()]})
    assert get_aicore_credentials().resource_group == "default"


def test_binding_name_takes_precedence_over_second_managed_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    chosen = _aicore_entry(binding_name="aicore")
    chosen["credentials"]["clientid"] = "chosen"
    _set_vcap(monkeypatch, {"aicore": [_aicore_entry(), chosen]})

    assert get_aicore_credentials().client_id == "chosen"


def test_two_unnamed_managed_entries_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_vcap(monkeypatch, {"aicore": [_aicore_entry(), _aicore_entry(name="other")]})

    with pytest.raises(BindingConfigurationError, match="Multiple aicore bindings"):
        get_aicore_credentials()


def test_user_provided_entry_tagged_aicore_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    ups = _aicore_entry(label="user-provided", name="my-ups", tags=["aicore"])
    _set_vcap(monkeypatch, {"user-provided": [ups]})

    assert get_service_credentials("aicore") is not None
    assert get_aicore_credentials().client_id == "fake-client-id"


def test_unrelated_user_provided_service_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    ups = _aicore_entry(label="user-provided", name="something-else", tags=["other"])
    _set_vcap(monkeypatch, {"user-provided": [ups]})

    assert get_service_credentials("aicore") is None


def test_env_var_secrets_are_ignored_without_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "AICORE_AUTH_URL": "https://auth.example.test",
        "AICORE_CLIENT_ID": "stale-id",
        "AICORE_CLIENT_SECRET": "stale-secret",
        "AICORE_BASE_URL": "https://api.example.test",
    }.items():
        monkeypatch.setenv(name, value)

    assert is_aicore_bound() is False
    with pytest.raises(BindingConfigurationError, match="No AI Core binding found"):
        get_aicore_credentials()


@pytest.mark.parametrize(
    "url",
    ["http://api.example.test", "https://user:pw@api.example.test", "https://api.example.test?x=1"],
)
def test_invalid_service_urls_are_rejected(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    entry = _aicore_entry()
    entry["credentials"]["serviceurls"]["AI_API_URL"] = url
    _set_vcap(monkeypatch, {"aicore": [entry]})

    with pytest.raises(BindingConfigurationError, match="invalid service URL"):
        get_aicore_credentials()


def test_missing_credential_field_is_reported_without_values(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = _aicore_entry()
    del entry["credentials"]["clientsecret"]
    _set_vcap(monkeypatch, {"aicore": [entry]})

    with pytest.raises(BindingConfigurationError, match="'clientsecret'"):
        get_aicore_credentials()


def test_invalid_vcap_json_does_not_leak_content(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VCAP_SERVICES", "{not-json secret-value")

    with pytest.raises(BindingConfigurationError) as excinfo:
        get_aicore_credentials()
    assert "secret-value" not in str(excinfo.value)


# --- local vcap-local.json loading -------------------------------------------


def _write_local_file(tmp_path: Path) -> Path:
    path = tmp_path / "vcap-local.json"
    path.write_text(json.dumps({"VCAP_SERVICES": {"aicore": [_aicore_entry(binding_name="aicore")]}}))
    return path


def test_local_file_populates_vcap_services(tmp_path: Path) -> None:
    path = _write_local_file(tmp_path)

    assert local_bindings.load_local_bindings(path) is True
    assert get_aicore_credentials().client_id == "fake-client-id"


def test_local_file_never_overrides_existing_vcap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = _write_local_file(tmp_path)
    _set_vcap(monkeypatch, {"xsuaa": []})

    assert local_bindings.load_local_bindings(path) is False
    assert json.loads(__import__("os").environ["VCAP_SERVICES"]) == {"xsuaa": []}


@pytest.mark.parametrize("marker", [("VCAP_APPLICATION", "{}"), ("APP_ENV", "production")])
def test_local_file_skipped_on_cloud_foundry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, marker: tuple
) -> None:
    path = _write_local_file(tmp_path)
    monkeypatch.setenv(*marker)

    assert local_bindings.load_local_bindings(path) is False
    assert is_aicore_bound() is False


def test_malformed_local_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "vcap-local.json"
    path.write_text(json.dumps({"aicore": []}))

    with pytest.raises(ValueError, match="VCAP_SERVICES"):
        local_bindings.load_local_bindings(path)


# --- consumers ---------------------------------------------------------------


def test_rpt_client_uses_binding_for_token_and_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.forecasting import rpt_client

    _set_vcap(monkeypatch, {"aicore": [_aicore_entry()]})
    monkeypatch.setenv("AICORE_RESOURCE_GROUP", "rg-test")
    captured: Dict[str, Any] = {}

    class _Resp:
        status_code = 200

        @staticmethod
        def json() -> Dict[str, Any]:
            return {"access_token": "tok", "expires_in": 3600}

    def _fake_post(url: str, data: Any, auth: Any, timeout: int) -> _Resp:
        captured.update(url=url, auth=auth)
        return _Resp()

    monkeypatch.setattr(rpt_client.requests, "post", _fake_post)
    client = rpt_client.SAPRPTClient()

    assert client.is_configured() is True
    headers = client._headers()
    assert captured == {
        "url": "https://auth.example.test/oauth/token",
        "auth": ("fake-client-id", "fake-client-secret"),
    }
    assert headers["Authorization"] == "Bearer tok"
    assert headers["AI-Resource-Group"] == "rg-test"
    assert client._base_v2_url() == "https://api.example.test/v2"


def test_real_sdk_builds_proxy_client_from_binding_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_vcap(monkeypatch, {"aicore": [_aicore_entry()]})

    client = ai_core.get_ai_proxy_client()

    assert client is ai_core.get_ai_proxy_client()  # cached
    assert str(client.base_url).rstrip("/") == "https://api.example.test/v2"


def test_precompute_disabled_without_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import ai_guidance_service

    monkeypatch.setenv("AICORE_CLIENT_SECRET", "stale-secret")
    monkeypatch.setattr(ai_guidance_service, "_runtime", None)

    assert ai_guidance_service.is_ai_precompute_enabled() is False
