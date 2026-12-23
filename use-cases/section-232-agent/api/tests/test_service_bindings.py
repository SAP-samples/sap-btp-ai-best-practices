"""Contract tests for api/app/integrations/service_bindings.py and the HANA engine.

Run:
    cd api && python -m pytest tests/test_service_bindings.py -v
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from app.integrations.service_bindings import (
    BindingConfigurationError,
    get_aicore_credentials,
    get_connectivity_credentials,
    get_destination_credentials,
    get_hana_credentials,
    get_service_credentials,
    validate_service_url,
)
from app.utils.hana import HANAConnection


def hana_connect_args(credentials) -> dict:
    """Return the TLS/schema connect arguments HANAConnection derives from a binding."""
    kwargs = HANAConnection(credentials).connect_kwargs()
    return {key: kwargs[key] for key in ("encrypt", "sslValidateCertificate", "currentSchema") if key in kwargs}


def aicore_binding(name: str = "app-aicore") -> dict:
    """Return one managed AI Core binding entry."""
    return {
        "name": name,
        "credentials": {
            "serviceurls": {"AI_API_URL": "https://api.ai.example.com"},
            "url": "https://tenant.authentication.example.com",
            "clientid": "aicore-client",
            "clientsecret": "aicore-secret",
        },
    }


def hana_user_provided(**overrides: object) -> dict:
    """Return a user-provided HANA binding tagged 'hana'."""
    credentials = {
        "host": "db.hana.example.com",
        "port": "443",
        "user": "APP_USER",
        "password": "hana-secret",
        "schema": "APP_SCHEMA",
        **overrides,
    }
    return {"name": "app-hana", "label": "user-provided", "tags": ["hana"], "credentials": credentials}


def with_vcap(services: dict) -> patch:
    """Patch os.environ with VCAP_SERVICES only (production, no local file)."""
    return patch.dict(os.environ, {"VCAP_SERVICES": json.dumps(services), "APP_ENV": "production"}, clear=True)


class ServiceSelectionTests(unittest.TestCase):
    """Binding selection order and ambiguity handling."""

    def test_binding_name_then_user_provided_tag_then_label(self) -> None:
        services = {
            "aicore": [aicore_binding()],
            "user-provided": [hana_user_provided()],
        }
        with with_vcap(services):
            self.assertEqual(get_service_credentials("aicore")["clientid"], "aicore-client")
            self.assertEqual(get_service_credentials("hana")["user"], "APP_USER")
            self.assertIsNone(get_service_credentials("xsuaa"))

        named = {"aicore": [aicore_binding("a"), {**aicore_binding("b"), "binding_name": "aicore"}]}
        with with_vcap(named):
            self.assertEqual(get_service_credentials("aicore")["clientid"], "aicore-client")

    def test_two_bindings_of_one_kind_are_ambiguous(self) -> None:
        with with_vcap({"aicore": [aicore_binding("a"), aicore_binding("b")]}):
            with self.assertRaisesRegex(BindingConfigurationError, "Multiple aicore bindings"):
                get_service_credentials("aicore")

    def test_instance_name_selects_one_of_several_destinations(self) -> None:
        def destination(name: str, uri: str) -> dict:
            return {
                "name": name,
                "credentials": {"uri": uri, "url": "https://auth.example.com", "clientid": "c", "clientsecret": "s"},
            }

        services = {"destination": [destination("one", "https://one.example.com"), destination("two", "https://two.example.com")]}
        with with_vcap(services):
            self.assertEqual(get_destination_credentials("two").uri, "https://two.example.com")
            with self.assertRaises(BindingConfigurationError):
                get_destination_credentials()

    def test_invalid_vcap_json_is_reported_without_content(self) -> None:
        with patch.dict(os.environ, {"VCAP_SERVICES": "{not-json secret"}, clear=True):
            with self.assertRaises(BindingConfigurationError) as caught:
                get_service_credentials("aicore")
        self.assertNotIn("secret", str(caught.exception))


class CredentialValidationTests(unittest.TestCase):
    """Typed credential getters."""

    def test_aicore_urls_are_normalized_and_secrets_hidden(self) -> None:
        with with_vcap({"aicore": [aicore_binding()]}):
            credentials = get_aicore_credentials()
        self.assertEqual(credentials.base_url, "https://api.ai.example.com/v2")
        self.assertEqual(credentials.auth_url, "https://tenant.authentication.example.com/oauth/token")
        self.assertEqual(credentials.resource_group, "default")
        self.assertNotIn("aicore-secret", repr(credentials))
        self.assertEqual(credentials.sdk_kwargs()["client_secret"], "aicore-secret")

    def test_missing_aicore_binding_is_a_clear_error(self) -> None:
        with with_vcap({}):
            with self.assertRaisesRegex(BindingConfigurationError, "AI Core binding missing"):
                get_aicore_credentials()

    def test_hana_user_provided_binding_and_tls_enforcement(self) -> None:
        with with_vcap({"user-provided": [hana_user_provided()]}):
            credentials = get_hana_credentials()
        self.assertEqual((credentials.host, credentials.port, credentials.schema), ("db.hana.example.com", 443, "APP_SCHEMA"))
        self.assertNotIn("hana-secret", repr(credentials))
        self.assertEqual(
            hana_connect_args(credentials),
            {"encrypt": True, "sslValidateCertificate": True, "currentSchema": "APP_SCHEMA"},
        )

        for override in ({"encrypt": "false"}, {"sslValidateCertificate": False}):
            with self.subTest(override=override), with_vcap({"user-provided": [hana_user_provided(**override)]}):
                with self.assertRaisesRegex(BindingConfigurationError, "TLS"):
                    get_hana_credentials()
        with with_vcap({"user-provided": [hana_user_provided(port="not-a-port")]}):
            with self.assertRaisesRegex(BindingConfigurationError, "valid port"):
                get_hana_credentials()

    def test_hana_without_schema_uses_login_schema(self) -> None:
        with with_vcap({"user-provided": [hana_user_provided(schema="")]}):
            credentials = get_hana_credentials()
        self.assertNotIn("currentSchema", hana_connect_args(credentials))

    def test_connectivity_key_variants(self) -> None:
        binding = {
            "name": "app-connectivity",
            "credentials": {
                "onpremise_proxy_host": "proxy.internal",
                "onpremise_proxy_port": 20003,
                "url": "https://auth.example.com",
                "clientid": "c",
                "clientsecret": "s",
            },
        }
        with with_vcap({"connectivity": [binding]}):
            credentials = get_connectivity_credentials()
        self.assertEqual((credentials.proxy_host, credentials.proxy_port), ("proxy.internal", "20003"))
        self.assertNotIn("'s'", repr(credentials))

    def test_service_urls_must_be_https_without_embedded_credentials(self) -> None:
        self.assertEqual(validate_service_url("https://x.example.com/", "Test"), "https://x.example.com")
        for bad in ("http://x.example.com", "https://user:pw@x.example.com", "https://x.example.com/?a=1", "not a url"):
            with self.subTest(url=bad), self.assertRaises(BindingConfigurationError):
                validate_service_url(bad, "Test")


if __name__ == "__main__":
    unittest.main()
