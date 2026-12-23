"""Public deployment contract for api/app/public_access.py.

Covers the three API-side guarantees of the public showcase deployment
(docs/public-access.md): the proxy credential check, the operation allowlist
(with a parity test against the private app) and the request body bounds.

Run:
    PYTHONPATH=api .venv/bin/python -m pytest -q tests/unit/test_public_access.py
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.integrations.service_bindings import BindingConfigurationError
from app import public_access
from app.public_access import (
    MAX_JSON_BODY,
    MULTIPART_OVERHEAD,
    PUBLIC_PROXY_TAG,
    PUBLIC_REQUESTS,
    PublicAccess,
    operation,
    proxy_token,
)

# Directory that contains the "app" package.
API_ROOT = Path(__file__).resolve().parents[2] / "api"
TOKEN = secrets.token_hex(32)


def proxy_vcap(token: str = TOKEN, tags: tuple[str, ...] = (PUBLIC_PROXY_TAG,)) -> dict:
    """Return a VCAP_SERVICES document with one public-proxy binding."""
    return {
        "user-provided": [
            {"name": "app-public-proxy", "tags": list(tags), "credentials": {"proxy_token": token}}
        ]
    }


def proxy_header(token: str = TOKEN) -> dict[str, str]:
    """Build the header the public Application Router adds."""
    return {"X-Public-Proxy-Token": token}


def echo_app() -> FastAPI:
    """Small app exposing a few allowed routes that echo what they received."""
    app = FastAPI()

    async def echo(request: Request) -> dict[str, object]:
        body = await request.body()
        return {
            "headers": sorted(request.headers.keys()),
            "body_length": len(body),
        }

    app.add_api_route("/api/health", echo, methods=["GET"])
    app.add_api_route("/api/ecns", echo, methods=["GET"])
    app.add_api_route("/api/ecns/delete", echo, methods=["POST"])
    app.add_api_route("/api/ecns/{ecn_row_id}/reviews", echo, methods=["POST"])
    app.add_api_route("/api/history", echo, methods=["DELETE"])
    app.add_api_route("/api/not-public", echo, methods=["GET"])

    @app.websocket("/api/ecns")
    async def socket(websocket) -> None:  # pragma: no cover - must never run
        await websocket.accept()

    return app


class ProxyTokenBindingTests(unittest.TestCase):
    """proxy_token() reads only a valid, unique tagged binding."""

    def test_valid_binding_returns_token(self) -> None:
        with patch.dict(os.environ, {"VCAP_SERVICES": json.dumps(proxy_vcap()), "APP_ENV": "production"}):
            self.assertEqual(proxy_token(), TOKEN.encode())

    def test_missing_wrong_or_short_values_stop_startup(self) -> None:
        for services in ({}, proxy_vcap(token="short"), proxy_vcap(token=TOKEN.upper()), proxy_vcap(tags=("other",))):
            with patch.dict(os.environ, {"VCAP_SERVICES": json.dumps(services), "APP_ENV": "production"}):
                with self.assertRaises(BindingConfigurationError) as context:
                    proxy_token()
                self.assertNotIn(TOKEN, str(context.exception))


class OperationAllowlistTests(unittest.TestCase):
    """The public list matches the private routes exactly (full parity)."""

    def test_public_requests_match_private_api_routes(self) -> None:
        from app.main import create_app

        # The private app (AUTH_MODE=local here) publishes its routes in the
        # OpenAPI document; FastAPI includes routers lazily, so app.routes is
        # not complete.
        private = {
            (method.upper(), path)
            for path, operations in create_app().openapi()["paths"].items()
            if path.startswith("/api/")
            for method in operations
        }
        self.assertEqual(
            private,
            set(PUBLIC_REQUESTS),
            "A route was added or removed: review it and update PUBLIC_REQUESTS in api/app/public_access.py",
        )

    def test_ids_are_normalized_to_one_safe_segment(self) -> None:
        def op(method: str, path: str) -> tuple[str, str]:
            return operation({"method": method, "path": path})

        row = "1b2c3d4e-0000-4000-8000-000000000000"
        self.assertEqual(op("POST", f"/api/ecns/{row}/reviews"), ("POST", "/api/ecns/{ecn_row_id}/reviews"))
        self.assertEqual(
            op("GET", f"/api/ecns/{row}/evidence/E-0123456789abcdef"),
            ("GET", "/api/ecns/{ecn_row_id}/evidence/{evidence_id}"),
        )
        # An exact path is never read as an id: POST /api/ecns/delete stays itself.
        self.assertEqual(op("POST", "/api/ecns/delete"), ("POST", "/api/ecns/delete"))
        for path in (f"/api/ecns/{row}/a/reviews", "/api/ecns/../reviews", "/api/ecns//reviews", "/api/ecns/.x/reviews"):
            self.assertNotIn(op("POST", path), PUBLIC_REQUESTS)


class PublicAccessMiddlewareTests(unittest.TestCase):
    """Credential check, header removal and body bounds."""

    def setUp(self) -> None:
        self.client = TestClient(PublicAccess(echo_app(), TOKEN.encode()))

    def test_health_is_open_for_cloud_foundry(self) -> None:
        self.assertEqual(self.client.get("/api/health").status_code, 200)

    def test_missing_wrong_or_duplicated_token_returns_403(self) -> None:
        self.assertEqual(self.client.get("/api/ecns").status_code, 403)
        self.assertEqual(
            self.client.get("/api/ecns", headers=proxy_header(secrets.token_hex(32))).status_code, 403
        )
        duplicated = self.client.get(
            "/api/ecns",
            headers=[("X-Public-Proxy-Token", TOKEN), ("X-Public-Proxy-Token", TOKEN)],
        )
        self.assertEqual(duplicated.status_code, 403)

    def test_valid_token_is_removed_before_the_handler(self) -> None:
        response = self.client.get("/api/ecns", headers=proxy_header())
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("x-public-proxy-token", response.json()["headers"])
        self.assertNotIn(TOKEN, response.text)

    def test_unlisted_operations_return_404_even_with_token(self) -> None:
        for method, path in (
            ("GET", "/api/not-public"),
            ("GET", "/docs"),
            ("GET", "/openapi.json"),
            ("DELETE", "/api/ecns"),
            ("GET", "/api/ecns/delete"),
        ):
            self.assertEqual(self.client.request(method, path, headers=proxy_header()).status_code, 404, path)

    def test_json_writes_are_bounded(self) -> None:
        ok = self.client.post("/api/ecns/item-1/reviews", headers=proxy_header(), json={"note": "ok"})
        self.assertEqual(ok.status_code, 200)
        empty = self.client.post("/api/ecns/item-1/reviews", headers=proxy_header())
        self.assertEqual(empty.status_code, 200)
        too_large = self.client.post(
            "/api/ecns/item-1/reviews",
            headers={**proxy_header(), "Content-Type": "application/json"},
            content=b"x" * (MAX_JSON_BODY + 1),
        )
        self.assertEqual(too_large.status_code, 413)
        wrong_type = self.client.post(
            "/api/ecns/item-1/reviews", headers={**proxy_header(), "Content-Type": "text/plain"}, content=b"hello"
        )
        self.assertEqual(wrong_type.status_code, 415)

    def test_literal_delete_route_and_delete_bodies(self) -> None:
        """POST /api/ecns/delete is forwarded; DELETE bodies are bounded like JSON writes."""
        deleted = self.client.post("/api/ecns/delete", headers=proxy_header(), json={"confirmation": "DELETE"})
        self.assertEqual(deleted.status_code, 200)
        reset = self.client.request("DELETE", "/api/history", headers=proxy_header(), json={"confirmation": "RESET"})
        self.assertEqual(reset.status_code, 200)
        too_large = self.client.request(
            "DELETE",
            "/api/history",
            headers={**proxy_header(), "Content-Type": "application/json"},
            content=b"x" * (MAX_JSON_BODY + 1),
        )
        self.assertEqual(too_large.status_code, 413)

    def test_multipart_only_on_listed_upload_routes(self) -> None:
        files = {"file": ("data.csv", b"a,b\n1,2\n", "text/csv")}
        refused = self.client.post("/api/ecns/item-1/reviews", headers=proxy_header(), files=files)
        self.assertEqual(refused.status_code, 415)
        limits = {"/api/ecns/item-1/reviews": 1024 * 1024}
        with patch.object(public_access, "MULTIPART_LIMITS", limits):
            allowed = self.client.post("/api/ecns/item-1/reviews", headers=proxy_header(), files=files)
            self.assertEqual(allowed.status_code, 200)
            too_large = self.client.post(
                "/api/ecns/item-1/reviews",
                headers=proxy_header(),
                files={"file": ("big.bin", b"x" * (1024 * 1024 + 1), "application/octet-stream")},
            )
            self.assertEqual(too_large.status_code, 413)

    def test_websockets_are_closed(self) -> None:
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/api/ecns", headers=proxy_header()) as websocket:
                websocket.receive_text()


class PublicStartupTests(unittest.TestCase):
    """AUTH_MODE=public never starts without the proxy binding."""

    def run_app_import(self, services: dict) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            "AUTH_MODE": "public",
            "APP_ENV": "production",
            "VCAP_SERVICES": json.dumps(services),
        }
        script = (
            "from fastapi.testclient import TestClient\n"
            "from app.main import app\n"
            "client = TestClient(app)\n"
            "print(client.get('/openapi.json', headers={'X-Public-Proxy-Token': '%s'}).status_code)\n"
            "print(client.get('/api/me').status_code)\n"
            "print(client.get('/api/health').status_code)\n" % TOKEN
        )
        return subprocess.run(
            [sys.executable, "-c", script], cwd=API_ROOT, env=env, capture_output=True, text=True, timeout=120
        )

    def test_upload_routes_get_their_configured_limits(self) -> None:
        """The real app allows multipart only on the three upload routes, sized from settings."""
        from app.main import create_app

        with patch.dict(
            os.environ,
            {
                "AUTH_MODE": "public",
                "APP_ENV": "production",
                "VCAP_SERVICES": json.dumps(proxy_vcap()),
                "MAX_JSON_UPLOAD_BYTES": "1000",
                "MAX_WORKBOOK_UPLOAD_BYTES": "2000",
                "DRAWING_MAX_UPLOAD_BYTES": "3000",
            },
        ):
            app = create_app()
        guard = next(m for m in app.user_middleware if m.cls is PublicAccess)
        self.assertEqual(
            guard.kwargs["upload_limits"],
            {
                "/api/uploads": 1000 + MULTIPART_OVERHEAD,
                "/api/reference-datasets": 2000 + MULTIPART_OVERHEAD,
                "/api/drawing-feasibility/assessments": 3000 + MULTIPART_OVERHEAD,
            },
        )
        # Added last, so it is the outermost middleware.
        self.assertIs(app.user_middleware[0].cls, PublicAccess)

    def test_startup_fails_without_binding(self) -> None:
        result = self.run_app_import({})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("BindingConfigurationError", result.stderr)

    def test_public_app_hides_docs_and_requires_proxy(self) -> None:
        result = self.run_app_import(proxy_vcap())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), ["404", "403", "200"])


if __name__ == "__main__":
    unittest.main()
