from __future__ import annotations

import json
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from api.app.price_changes.btp_destination import (
    BtpDestinationClient,
    DestinationAuthenticationError,
    DestinationServiceError,
)


class FakeResponse:
    """Minimal response object used by destination client tests."""

    def __init__(self, status_code: int, payload: dict[str, object]) -> None:
        """Store the response status and JSON payload for assertions."""
        self.status_code = status_code
        self.payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, object]:
        """Return the configured JSON payload."""
        return self.payload


class FakeSession:
    """Records outbound HTTP requests and returns queued fake responses."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        """Initialize the fake session with responses consumed in order."""
        self.responses = responses
        self.requests: list[dict[str, object]] = []

    def request(self, method: str, url: str, **kwargs: object) -> FakeResponse:
        """Record an outbound request and return the next configured response."""
        self.requests.append({"method": method, "url": url, **kwargs})
        return self.responses.pop(0)


def build_vcap(service_name: str = "email-price-classifier-destination") -> str:
    """Build a redacted Destination service VCAP payload for tests."""
    return json.dumps(
        {
            "destination": [
                {
                    "name": service_name,
                    "label": "destination",
                    "tags": ["destination"],
                    "credentials": {
                        "clientid": "destination-client",
                        "clientsecret": "destination-secret",
                        "url": "https://auth.example",
                        "uri": "https://destination.example",
                    },
                }
            ]
        }
    )


class BtpDestinationClientTests(unittest.TestCase):
    """Covers BTP Destination service auth for Gmail access."""

    def test_missing_vcap_services_gives_actionable_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            client = BtpDestinationClient(
                destination_name="GMAIL_API_READONLY",
                destination_level="subaccount",
                refresh_token_property="GMAIL_REFRESH_TOKEN",
                destination_service_name="email-price-classifier-destination",
                session=FakeSession([]),
                now=lambda: datetime(2026, 5, 5, tzinfo=timezone.utc),
            )

            with self.assertRaisesRegex(DestinationServiceError, "VCAP_SERVICES"):
                client.resolve_runtime_destination()

    def test_single_destination_binding_can_use_cds_bind_alias(self) -> None:
        session = FakeSession(
            [
                FakeResponse(200, {"access_token": "destination-service-token"}),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "Name": "GMAIL_API_READONLY",
                            "URL": "https://gmail.googleapis.com/gmail/v1",
                            "GMAIL_REFRESH_TOKEN": "google-refresh-token",
                        }
                    },
                ),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "URL": "https://gmail.googleapis.com/gmail/v1",
                        },
                        "authTokens": [
                            {
                                "type": "Bearer",
                                "value": "opaque",
                                "expires_in": 3600,
                                "http_header": {
                                    "key": "Authorization",
                                    "value": "Bearer gmail-access-token",
                                },
                            }
                        ],
                    },
                ),
            ]
        )

        with patch.dict(os.environ, {"VCAP_SERVICES": build_vcap("destinations")}, clear=True):
            client = BtpDestinationClient(
                destination_name="GMAIL_API_READONLY",
                destination_level="subaccount",
                refresh_token_property="GMAIL_REFRESH_TOKEN",
                destination_service_name="email-price-classifier-destination",
                session=session,
                now=lambda: datetime(2026, 5, 5, tzinfo=timezone.utc),
            )

            runtime_destination = client.resolve_runtime_destination()

        self.assertEqual(runtime_destination.url, "https://gmail.googleapis.com/gmail/v1")

    def test_runtime_destination_uses_refresh_token_property_header(self) -> None:
        session = FakeSession(
            [
                FakeResponse(200, {"access_token": "destination-service-token"}),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "Name": "GMAIL_API_READONLY",
                            "URL": "https://gmail.googleapis.com/gmail/v1",
                            "GMAIL_REFRESH_TOKEN": "google-refresh-token",
                        }
                    },
                ),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "URL": "https://gmail.googleapis.com/gmail/v1",
                        },
                        "authTokens": [
                            {
                                "type": "Bearer",
                                "value": "opaque",
                                "expires_in": 3600,
                                "http_header": {
                                    "key": "Authorization",
                                    "value": "Bearer gmail-access-token",
                                },
                            }
                        ],
                    },
                ),
            ]
        )

        with patch.dict(os.environ, {"VCAP_SERVICES": build_vcap()}, clear=True):
            client = BtpDestinationClient(
                destination_name="GMAIL_API_READONLY",
                destination_level="subaccount",
                refresh_token_property="GMAIL_REFRESH_TOKEN",
                destination_service_name="email-price-classifier-destination",
                session=session,
                now=lambda: datetime(2026, 5, 5, tzinfo=timezone.utc),
            )

            runtime_destination = client.resolve_runtime_destination()

        self.assertEqual(runtime_destination.url, "https://gmail.googleapis.com/gmail/v1")
        self.assertEqual(runtime_destination.headers["Authorization"], "Bearer gmail-access-token")
        self.assertEqual(
            session.requests[2]["url"],
            "https://destination.example/destination-configuration/v2/destinations/GMAIL_API_READONLY@subaccount",
        )
        self.assertEqual(session.requests[2]["headers"]["X-refresh-token"], "google-refresh-token")
        self.assertEqual(
            session.requests[2]["headers"]["Authorization"],
            "Bearer destination-service-token",
        )

    def test_invalid_grant_maps_to_reauthorization_error(self) -> None:
        session = FakeSession(
            [
                FakeResponse(200, {"access_token": "destination-service-token"}),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "Name": "GMAIL_API_READONLY",
                            "URL": "https://gmail.googleapis.com/gmail/v1",
                            "GMAIL_REFRESH_TOKEN": "revoked-token",
                        }
                    },
                ),
                FakeResponse(
                    401,
                    {
                        "error": "invalid_grant",
                        "error_description": "Token has been expired or revoked.",
                    },
                ),
            ]
        )

        with patch.dict(os.environ, {"VCAP_SERVICES": build_vcap()}, clear=True):
            client = BtpDestinationClient(
                destination_name="GMAIL_API_READONLY",
                destination_level="subaccount",
                refresh_token_property="GMAIL_REFRESH_TOKEN",
                destination_service_name="email-price-classifier-destination",
                session=session,
                now=lambda: datetime(2026, 5, 5, tzinfo=timezone.utc),
            )

            with self.assertRaisesRegex(DestinationAuthenticationError, "re-authorize Gmail"):
                client.resolve_runtime_destination()

    def test_auth_token_error_maps_to_reauthorization_error(self) -> None:
        session = FakeSession(
            [
                FakeResponse(200, {"access_token": "destination-service-token"}),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "Name": "GMAIL_API_READONLY",
                            "URL": "https://gmail.googleapis.com/gmail/v1",
                            "GMAIL_REFRESH_TOKEN": "revoked-token",
                        }
                    },
                ),
                FakeResponse(
                    200,
                    {
                        "destinationConfiguration": {
                            "URL": "https://gmail.googleapis.com/gmail/v1",
                        },
                        "authTokens": [
                            {
                                "type": "",
                                "value": "",
                                "error": "Token has been expired or revoked.",
                                "expires_in": "0",
                            }
                        ],
                    },
                ),
            ]
        )

        with patch.dict(os.environ, {"VCAP_SERVICES": build_vcap()}, clear=True):
            client = BtpDestinationClient(
                destination_name="GMAIL_API_READONLY",
                destination_level="subaccount",
                refresh_token_property="GMAIL_REFRESH_TOKEN",
                destination_service_name="email-price-classifier-destination",
                session=session,
                now=lambda: datetime(2026, 5, 5, tzinfo=timezone.utc),
            )

            with self.assertRaisesRegex(DestinationAuthenticationError, "re-authorize Gmail"):
                client.resolve_runtime_destination()


if __name__ == "__main__":
    unittest.main()
