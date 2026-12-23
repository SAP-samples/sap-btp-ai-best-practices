"""User authentication contract for api/app/security.py.

Signs real RS256 JWTs with a throwaway RSA key pair and validates them end to
end through SAP's ``sap-xssec`` library, exactly as the deployed API does with
tokens forwarded by the Application Router.

Run:
    PYTHONPATH=api .venv/bin/python -m pytest -q tests/unit/test_security.py

The unit-test conftest selects AUTH_MODE=local by default; these tests remove
it again so the default (xsuaa) is exercised.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.integrations import service_bindings
from app.routers.user_session import router as user_session_router
from app.security import load_xsuaa_credentials

CLIENT_ID = "sb-app-test!t1"
XSAPPNAME = "app-test!t1"


def make_key() -> tuple[rsa.RSAPrivateKey, str]:
    """Create an RSA key pair; return the private key and the public PEM."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return key, pem.decode()


SIGNING_KEY, PUBLIC_PEM = make_key()
OTHER_KEY, _ = make_key()


def make_token(scopes=(f"{XSAPPNAME}.User",), key=SIGNING_KEY, expires_in=600) -> str:
    """Sign an XSUAA-shaped user token.

    Args:
        scopes: Scopes to put in the token.
        key: Private key used to sign (use OTHER_KEY for a bad signature).
        expires_in: Seconds until expiry (negative for an expired token).

    Returns:
        Encoded JWT.
    """
    now = int(time.time())
    claims = {
        "cid": CLIENT_ID,
        "zid": "zone-1",
        "aud": [CLIENT_ID],
        "scope": list(scopes),
        "grant_type": "authorization_code",
        "user_name": "jane.doe@example.com",
        "email": "jane.doe@example.com",
        "given_name": "Jane",
        "family_name": "Doe",
        "iat": now,
        "exp": now + expires_in,
    }
    return jwt.encode(claims, key, algorithm="RS256")


def xsuaa_vcap() -> dict:
    """Return a VCAP_SERVICES document with one XSUAA binding."""
    credentials = {
        "clientid": CLIENT_ID,
        "clientsecret": secrets.token_hex(8),
        "xsappname": XSAPPNAME,
        "url": "https://test.authentication.example.com",
        "uaadomain": "authentication.example.com",
        "verificationkey": PUBLIC_PEM,
    }
    return {"xsuaa": [{"name": "app-xsuaa", "credentials": credentials}]}


def bearer(token: str) -> dict[str, str]:
    """Build an Authorization header."""
    return {"Authorization": f"Bearer {token}"}


class SecurityTests(unittest.TestCase):
    """401/403/500 enforcement of require_user."""

    def setUp(self) -> None:
        self.env = patch.dict(
            os.environ,
            {"VCAP_SERVICES": json.dumps(xsuaa_vcap()), "APP_ENV": "production"},
        )
        self.env.start()
        os.environ.pop("AUTH_MODE", None)
        app = FastAPI()
        app.include_router(user_session_router)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.env.stop()

    def test_valid_token_returns_identity(self) -> None:
        response = self.client.get("/api/me", headers=bearer(make_token()))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "user_id": "jane.doe@example.com",
                "email": "jane.doe@example.com",
                "given_name": "Jane",
                "family_name": "Doe",
                "display_name": "Jane Doe",
                "sign_in_required": True,
            },
        )

    def test_missing_bad_and_expired_tokens_return_401(self) -> None:
        missing = self.client.get("/api/me")
        self.assertEqual(missing.status_code, 401)
        self.assertEqual(missing.headers["www-authenticate"], "Bearer")
        for bad in (make_token(key=OTHER_KEY), make_token(expires_in=-60), "not-a-jwt"):
            self.assertEqual(self.client.get("/api/me", headers=bearer(bad)).status_code, 401)

    def test_former_shared_api_key_is_rejected(self) -> None:
        response = self.client.get("/api/me", headers={"X-API-Key": secrets.token_hex(32)})
        self.assertEqual(response.status_code, 401)

    def test_token_without_role_collection_scope_returns_403(self) -> None:
        response = self.client.get("/api/me", headers=bearer(make_token(("openid",))))
        self.assertEqual(response.status_code, 403)

    def test_auth_rejection_is_logged_without_token(self) -> None:
        token = make_token(key=OTHER_KEY)
        with self.assertLogs("app.security", level="WARNING") as logs:
            self.client.get("/api/me", headers=bearer(token))
        output = "\n".join(logs.output)
        self.assertIn("security_event action=auth_rejected status=401", output)
        self.assertNotIn(token, output)

    def test_fail_closed_misconfiguration(self) -> None:
        with patch.dict(os.environ, {"AUTH_MODE": "none"}):
            self.assertEqual(self.client.get("/api/me", headers=bearer(make_token())).status_code, 500)
        with patch.dict(os.environ, {"AUTH_MODE": "local"}):
            self.assertEqual(self.client.get("/api/me").status_code, 500)
        with patch.dict(os.environ, {"VCAP_SERVICES": "{}"}):
            self.assertEqual(self.client.get("/api/me", headers=bearer(make_token())).status_code, 500)

    def test_local_mode_outside_production(self) -> None:
        with patch.dict(os.environ, {"AUTH_MODE": "local", "APP_ENV": "development"}):
            response = self.client.get("/api/me")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["user_id"], "local-developer")
        self.assertFalse(response.json()["sign_in_required"])

    def test_public_mode_is_allowed_in_production_as_fixed_user(self) -> None:
        # Public mode ignores any token; PublicAccess guards the API instead.
        with patch.dict(os.environ, {"AUTH_MODE": "public", "VCAP_SERVICES": "{}"}):
            response = self.client.get("/api/me", headers=bearer(make_token(key=OTHER_KEY)))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["user_id"], "public")
        self.assertFalse(response.json()["sign_in_required"])


class LocalBindingFileTests(unittest.TestCase):
    """vcap-local.json is a development convenience only."""

    def test_local_vcap_file_is_used_only_outside_production_and_cf(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            local_file = Path(directory) / "vcap-local.json"
            local_file.write_text(json.dumps({"VCAP_SERVICES": xsuaa_vcap()}))
            with patch.object(service_bindings, "LOCAL_VCAP_PATH", local_file), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("VCAP_SERVICES", None)
                os.environ.pop("VCAP_APPLICATION", None)
                os.environ["APP_ENV"] = "development"
                self.assertEqual(load_xsuaa_credentials()["clientid"], CLIENT_ID)
                os.environ["APP_ENV"] = "production"
                self.assertIsNone(load_xsuaa_credentials())
                os.environ["APP_ENV"] = "development"
                os.environ["VCAP_APPLICATION"] = "{}"
                self.assertIsNone(load_xsuaa_credentials())


class ApiRouteCoverageTests(unittest.TestCase):
    """Every /api route of the real app, except health, requires a user token."""

    OPEN_PATHS = {"/api/health"}
    # 37 business operations plus GET /api/me; raise when routes are added.
    MINIMUM_PROTECTED_OPERATIONS = 37

    def test_every_api_route_rejects_anonymous_and_api_key_calls(self) -> None:
        from app.main import create_app

        with patch.dict(os.environ, {"VCAP_SERVICES": json.dumps(xsuaa_vcap()), "APP_ENV": "production"}):
            os.environ.pop("AUTH_MODE", None)
            app = create_app()
            # No "with": the lifespan (HANA, AI Core) never starts, so a 401
            # proves the dependency rejected the call before any handler ran.
            client = TestClient(app)
            checked = 0
            # FastAPI includes routers lazily, so read the operations from the
            # OpenAPI document instead of app.routes.
            for route_path, operations in app.openapi()["paths"].items():
                if not route_path.startswith("/api/") or route_path in self.OPEN_PATHS:
                    continue
                path = re.sub(r"\{[^}]+\}", "x", route_path)
                for method in operations:
                    for headers in ({}, {"X-API-Key": secrets.token_hex(32)}):
                        response = client.request(method.upper(), path, headers=headers)
                        self.assertEqual(response.status_code, 401, f"{method} {route_path} -> {response.status_code}")
                        self.assertEqual(response.json()["code"], "AUTH_REQUIRED")
                    checked += 1
        self.assertGreaterEqual(checked, self.MINIMUM_PROTECTED_OPERATIONS)


if __name__ == "__main__":
    unittest.main()
