"""Public deployment contract for api/app/public_access.py.

Covers the three API-side guarantees of the public showcase deployment
(docs/public-access.md): the proxy credential check, the operation allowlist
(with a parity test against the private app) and the request body bounds.

Run:
    .venv/bin/python -m unittest tests.test_public_access -v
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
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from api.app.integrations.service_bindings import BindingConfigurationError
from api.app.public_access import (
    MAX_JSON_BODY,
    MAX_MULTIPART_BODY,
    PUBLIC_PROXY_TAG,
    PUBLIC_REQUESTS,
    PublicAccess,
    operation,
    proxy_token,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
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
    app.add_api_route("/api/price-change-drafts", echo, methods=["GET"])
    app.add_api_route("/api/price-change-drafts/{draft_id}", echo, methods=["PATCH"])
    app.add_api_route("/api/price-change-drafts/{draft_id}/approve", echo, methods=["POST"])
    app.add_api_route("/api/emails/manual", echo, methods=["POST"])
    app.add_api_route("/api/emails/manual-with-attachments", echo, methods=["POST"])
    app.add_api_route("/api/not-public", echo, methods=["GET"])

    @app.websocket("/api/price-change-drafts")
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
        from api.app.main import app

        private = {
            (method, route.path)
            for route in app.routes
            if isinstance(route, APIRoute) and route.path.startswith("/api/")
            for method in route.methods
            if method != "HEAD"
        }
        self.assertEqual(
            private,
            set(PUBLIC_REQUESTS),
            "A route was added or removed: review it and update PUBLIC_REQUESTS in api/app/public_access.py",
        )

    def test_ids_are_normalized_to_one_safe_segment(self) -> None:
        def op(method: str, path: str) -> tuple[str, str]:
            return operation({"method": method, "path": path})

        self.assertEqual(op("PATCH", "/api/price-change-drafts/draft-abc"), ("PATCH", "/api/price-change-drafts/{draft_id}"))
        self.assertEqual(
            op("POST", "/api/price-change-drafts/draft-abc/approve"),
            ("POST", "/api/price-change-drafts/{draft_id}/approve"),
        )
        self.assertEqual(
            op("GET", "/api/processing-runs/manual-1f0e-22"), ("GET", "/api/processing-runs/{processing_run_id}")
        )
        for path in ("/api/price-change-drafts/a/b", "/api/price-change-drafts/..", "/api/processing-runs/"):
            self.assertNotIn(op("GET", path), PUBLIC_REQUESTS)


class PublicAccessMiddlewareTests(unittest.TestCase):
    """Credential check, header removal and body bounds."""

    def setUp(self) -> None:
        self.client = TestClient(PublicAccess(echo_app(), TOKEN.encode()))

    def test_health_is_open_for_cloud_foundry(self) -> None:
        self.assertEqual(self.client.get("/api/health").status_code, 200)

    def test_missing_wrong_or_duplicated_token_returns_403(self) -> None:
        self.assertEqual(self.client.get("/api/price-change-drafts").status_code, 403)
        self.assertEqual(
            self.client.get("/api/price-change-drafts", headers=proxy_header(secrets.token_hex(32))).status_code, 403
        )
        duplicated = self.client.get(
            "/api/price-change-drafts",
            headers=[("X-Public-Proxy-Token", TOKEN), ("X-Public-Proxy-Token", TOKEN)],
        )
        self.assertEqual(duplicated.status_code, 403)

    def test_valid_token_is_removed_before_the_handler(self) -> None:
        response = self.client.get("/api/price-change-drafts", headers=proxy_header())
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("x-public-proxy-token", response.json()["headers"])
        self.assertNotIn(TOKEN, response.text)

    def test_unlisted_operations_return_404_even_with_token(self) -> None:
        for method, path in (("GET", "/api/not-public"), ("GET", "/docs"), ("GET", "/openapi.json"), ("DELETE", "/api/price-change-drafts")):
            self.assertEqual(self.client.request(method, path, headers=proxy_header()).status_code, 404, path)

    def test_json_writes_are_bounded(self) -> None:
        ok = self.client.patch("/api/price-change-drafts/draft-1", headers=proxy_header(), json={"new_price": 1})
        self.assertEqual(ok.status_code, 200)
        empty = self.client.post("/api/price-change-drafts/draft-1/approve", headers=proxy_header())
        self.assertEqual(empty.status_code, 200)
        too_large = self.client.post(
            "/api/emails/manual",
            headers={**proxy_header(), "Content-Type": "application/json"},
            content=b"x" * (MAX_JSON_BODY + 1),
        )
        self.assertEqual(too_large.status_code, 413)
        wrong_type = self.client.post(
            "/api/emails/manual", headers={**proxy_header(), "Content-Type": "text/plain"}, content=b"hello"
        )
        self.assertEqual(wrong_type.status_code, 415)

    def test_multipart_only_on_the_attachment_route(self) -> None:
        files = {"attachments": ("prices.csv", b"a,b\n1,2\n", "text/csv")}
        data = {"sender_email": "a@example.com", "subject": "s", "body": "b"}
        allowed = self.client.post("/api/emails/manual-with-attachments", headers=proxy_header(), files=files, data=data)
        self.assertEqual(allowed.status_code, 200)
        self.assertGreater(allowed.json()["body_length"], 0)
        refused = self.client.post("/api/emails/manual", headers=proxy_header(), files=files, data=data)
        self.assertEqual(refused.status_code, 415)
        self.assertGreater(MAX_MULTIPART_BODY, MAX_JSON_BODY)

    def test_websockets_are_closed(self) -> None:
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/api/price-change-drafts", headers=proxy_header()) as websocket:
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
            "from api.app.main import app\n"
            "client = TestClient(app)\n"
            "print(client.get('/openapi.json', headers={'X-Public-Proxy-Token': '%s'}).status_code)\n"
            "print(client.get('/api/me').status_code)\n"
            "print(client.get('/api/health').status_code)\n" % TOKEN
        )
        return subprocess.run(
            [sys.executable, "-c", script], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120
        )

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
