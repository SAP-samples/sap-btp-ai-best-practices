from __future__ import annotations

import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from api.app.price_changes.s4_btp_connectivity import (
    S4BtpConnectivityClient,
    S4BtpConnectivityError,
    load_s4_btp_connectivity_config,
    sanitize_text,
)


class FakeResponse:
    """Small fake response for Destination, Connectivity, and S/4 tests."""

    def __init__(self, status_code: int, payload: dict[str, object] | str) -> None:
        """Store the fake response payload.

        Args:
            status_code: HTTP status code to expose.
            payload: JSON-like object or text body.
        """
        self.status_code = status_code
        self.payload = payload
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self.content = self.text.encode("utf-8")
        self.headers = {"Content-Type": "application/json"}
        self.reason = "OK" if status_code < 400 else "Error"

    def json(self) -> dict[str, object]:
        """Return the fake JSON payload.

        Returns:
            JSON payload dictionary.
        """
        if isinstance(self.payload, dict):
            return self.payload
        raise ValueError("not json")


class FakeSession:
    """Records requests and returns queued responses."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        """Create a fake session.

        Args:
            responses: Responses returned in request order.
        """
        self.responses = responses
        self.requests: list[dict[str, object]] = []

    def request(self, method: str, url: str, **kwargs: object) -> FakeResponse:
        """Record a request and return the next fake response.

        Args:
            method: HTTP method.
            url: Request URL.
            kwargs: Request options.

        Returns:
            Next queued FakeResponse.
        """
        self.requests.append({"method": method, "url": url, **kwargs})
        return self.responses.pop(0)


def btp_vcap_services(include_connectivity: bool = True) -> dict[str, object]:
    """Return VCAP_SERVICES with Destination and (optionally) Connectivity bindings.

    Args:
        include_connectivity: Whether to include the Connectivity binding.

    Returns:
        VCAP_SERVICES-shaped mapping.
    """
    services: dict[str, object] = {
        "destination": [
            {
                "name": "email-price-classifier-destination",
                "credentials": {
                    "uri": "https://destination.example",
                    "url": "https://tenant.authentication.example",
                    "clientid": "destination-client",
                    "clientsecret": "destination-secret",
                },
            }
        ]
    }
    if include_connectivity:
        services["connectivity"] = [
            {
                "name": "email-price-classifier-connectivity",
                "credentials": {
                    "onpremise_proxy_host": "connectivityproxy.internal.example",
                    "onpremise_proxy_http_port": "20003",
                    "token_service_url": "https://tenant.authentication.example",
                    "clientid": "connectivity-client",
                    "clientsecret": "connectivity-secret",
                },
            }
        ]
    return services


def complete_btp_env(include_connectivity: bool = True) -> dict[str, str]:
    """Return env for S/4 BTP mode: bindings in VCAP_SERVICES plus non-secret settings.

    Args:
        include_connectivity: Whether the Connectivity service is bound.

    Returns:
        Environment variables needed for destination mode.
    """
    return {
        "VCAP_SERVICES": json.dumps(btp_vcap_services(include_connectivity)),
        "S4_DESTINATION_NAME": "S4_SIA_550_HTTP",
        "S4_CLIENT": "550",
        "S4_VERIFY": "false",
    }


class S4BtpConnectivityTests(unittest.TestCase):
    """Covers S/4 Destination + Connectivity runtime setup."""

    def test_env_config_is_present_only_when_all_required_values_are_set(self) -> None:
        """Verify automatic destination-mode selection requires complete settings."""
        with patch.dict(os.environ, complete_btp_env(), clear=True):
            config = load_s4_btp_connectivity_config()

        self.assertIsNotNone(config)
        self.assertEqual(config.destination_name, "S4_SIA_550_HTTP")
        self.assertEqual(config.connectivity_proxy_port, "20003")
        self.assertFalse(config.verify)

        with patch.dict(os.environ, complete_btp_env(include_connectivity=False), clear=True):
            self.assertIsNone(load_s4_btp_connectivity_config())

        without_name = complete_btp_env()
        del without_name["S4_DESTINATION_NAME"]
        with patch.dict(os.environ, without_name, clear=True):
            self.assertIsNone(load_s4_btp_connectivity_config())

    def test_config_hides_client_secrets_from_repr(self) -> None:
        """Verify secrets taken from bindings never appear in repr/log output."""
        with patch.dict(os.environ, complete_btp_env(), clear=True):
            config = load_s4_btp_connectivity_config()
        self.assertNotIn("destination-secret", repr(config))
        self.assertNotIn("connectivity-secret", repr(config))

    def test_runtime_context_uses_destination_auth_and_connectivity_proxy(self) -> None:
        """Verify Destination and Connectivity tokens build one proxied S/4 context."""
        now = datetime(2026, 5, 29, 10, 0, tzinfo=timezone.utc)
        session = FakeSession(
            [
                FakeResponse(200, {"access_token": "destination-token", "expires_in": 3600}),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "Name": "S4_SIA_550_HTTP",
                            "URL": "http://s4-virtual-host:44301",
                            "ProxyType": "OnPremise",
                            "Authentication": "BasicAuthentication",
                            "sap-client": "551",
                        },
                        "authTokens": [
                            {
                                "type": "Basic",
                                "value": "basic-token",
                                "expires_in": 3600,
                                "http_header": {
                                    "key": "Authorization",
                                    "value": "Basic basic-token",
                                },
                            }
                        ],
                    },
                ),
                FakeResponse(200, {"access_token": "connectivity-token", "expires_in": 3600}),
            ]
        )
        with patch.dict(os.environ, complete_btp_env(), clear=True):
            config = load_s4_btp_connectivity_config()
        assert config is not None

        client = S4BtpConnectivityClient(config, session=session, now=lambda: now)
        context = client.resolve_runtime_context()

        self.assertEqual(context.base_url, "http://s4-virtual-host:44301")
        self.assertEqual(context.client, "551")
        self.assertEqual(context.headers["Authorization"], "Basic basic-token")
        self.assertEqual(context.headers["Proxy-Authorization"], "Bearer connectivity-token")
        self.assertEqual(
            context.proxies,
            {
                "http": "http://connectivityproxy.internal.example:20003",
                "https": "http://connectivityproxy.internal.example:20003",
            },
        )
        self.assertFalse(context.verify)
        self.assertGreater(context.expires_at, now + timedelta(minutes=50))
        self.assertEqual(
            session.requests[1]["url"],
            "https://destination.example/destination-configuration/v1/destinations/S4_SIA_550_HTTP",
        )

        cached = client.resolve_runtime_context()
        self.assertIs(cached, context)
        self.assertEqual(len(session.requests), 3)

    def test_destination_mode_requires_onpremise_proxy_type(self) -> None:
        """Verify Internet destinations are rejected for private S/4 connectivity."""
        session = FakeSession(
            [
                FakeResponse(200, {"access_token": "destination-token", "expires_in": 3600}),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "URL": "https://public.example",
                            "ProxyType": "Internet",
                            "Authentication": "BasicAuthentication",
                        },
                        "authTokens": [
                            {
                                "http_header": {
                                    "key": "Authorization",
                                    "value": "Basic basic-token",
                                }
                            }
                        ],
                    },
                ),
                FakeResponse(200, {"access_token": "connectivity-token", "expires_in": 3600}),
            ]
        )
        with patch.dict(os.environ, complete_btp_env(), clear=True):
            config = load_s4_btp_connectivity_config()
        assert config is not None

        client = S4BtpConnectivityClient(config, session=session)

        with self.assertRaisesRegex(S4BtpConnectivityError, "ProxyType=OnPremise"):
            client.resolve_runtime_context()

    def test_sanitize_text_redacts_sensitive_values(self) -> None:
        """Verify diagnostic strings do not leak bearer/basic/client secrets."""
        raw = (
            '{"access_token":"abc123","client_secret":"super-secret",'
            '"Authorization":"Bearer token-value","password":"pw"} Basic another-token'
        )

        sanitized = sanitize_text(raw)

        self.assertNotIn("abc123", sanitized)
        self.assertNotIn("super-secret", sanitized)
        self.assertNotIn("token-value", sanitized)
        self.assertNotIn("another-token", sanitized)
        self.assertNotIn('"pw"', sanitized)


if __name__ == "__main__":
    unittest.main()
