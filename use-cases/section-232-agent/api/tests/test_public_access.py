"""Public deployment contract for api/app/public_access.py.

Covers the three API-side guarantees of the public showcase deployment
(docs/public-access.md): the proxy credential check, the operation allowlist
(with a parity test against the private app) and the request body bounds.

Run:
    cd api && python -m pytest tests/test_public_access.py -v
"""

from __future__ import annotations

import json
import os
import re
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
    public_upload_limits,
    PUBLIC_PROXY_TAG,
    PUBLIC_REQUESTS,
    PublicAccess,
    operation,
    proxy_token,
)

# Directory that contains the "app" package (api/ in the usual layout).
API_ROOT = Path(__file__).resolve().parents[1]
TOKEN = secrets.token_hex(32)
ITEMS = "/api/metal-composition/items"
CLASSIFY = ITEMS + "/mm:1001/classify"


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
    app.add_api_route(ITEMS, echo, methods=["GET"])
    app.add_api_route(ITEMS + "/{item_id}/classify", echo, methods=["POST", "DELETE"])
    app.add_api_route(ITEMS + "/{item_id}/documents/upload", echo, methods=["POST"])
    app.add_api_route("/api/not-public", echo, methods=["GET"])

    @app.websocket(ITEMS)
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
        from app.main import app

        # Read the routes from the OpenAPI document, not app.routes: recent
        # FastAPI versions include routers lazily, so app.routes may only list
        # the routes declared directly on the app. Run this test with a private
        # AUTH_MODE (the public app disables /openapi.json, not app.openapi()).
        private = {
            (method.upper(), path)
            for path, operations in app.openapi()["paths"].items()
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

        self.assertEqual(op("POST", ITEMS + "/mm:1001/classify"), ("POST", ITEMS + "/{item_id}/classify"))
        # Every listed template round-trips from a concrete id path.
        for method, template in PUBLIC_REQUESTS:
            concrete = re.sub(r"\{[^/]+?\}", "id-1", template)
            self.assertEqual(op(method, concrete), (method, template), template)
        for path in (ITEMS + "/a/b/classify", ITEMS + "/../classify", ITEMS + "//classify"):
            self.assertNotIn(op("GET", path), PUBLIC_REQUESTS)


class PublicAccessMiddlewareTests(unittest.TestCase):
    """Credential check, header removal and body bounds."""

    def setUp(self) -> None:
        self.client = TestClient(PublicAccess(echo_app(), TOKEN.encode()))

    def test_health_is_open_for_cloud_foundry(self) -> None:
        self.assertEqual(self.client.get("/api/health").status_code, 200)

    def test_missing_wrong_or_duplicated_token_returns_403(self) -> None:
        self.assertEqual(self.client.get(ITEMS).status_code, 403)
        self.assertEqual(
            self.client.get(ITEMS, headers=proxy_header(secrets.token_hex(32))).status_code, 403
        )
        duplicated = self.client.get(
            ITEMS,
            headers=[("X-Public-Proxy-Token", TOKEN), ("X-Public-Proxy-Token", TOKEN)],
        )
        self.assertEqual(duplicated.status_code, 403)

    def test_valid_token_is_removed_before_the_handler(self) -> None:
        response = self.client.get(ITEMS, headers=proxy_header())
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("x-public-proxy-token", response.json()["headers"])
        self.assertNotIn(TOKEN, response.text)

    def test_unlisted_operations_return_404_even_with_token(self) -> None:
        for method, path in (("GET", "/api/not-public"), ("GET", "/docs"), ("GET", "/openapi.json"), ("DELETE", ITEMS)):
            self.assertEqual(self.client.request(method, path, headers=proxy_header()).status_code, 404, path)

    def test_json_writes_are_bounded(self) -> None:
        ok = self.client.post(CLASSIFY, headers=proxy_header(), json={"note": "ok"})
        self.assertEqual(ok.status_code, 200)
        empty = self.client.post(CLASSIFY, headers=proxy_header())
        self.assertEqual(empty.status_code, 200)
        too_large = self.client.post(
            CLASSIFY,
            headers={**proxy_header(), "Content-Type": "application/json"},
            content=b"x" * (MAX_JSON_BODY + 1),
        )
        self.assertEqual(too_large.status_code, 413)
        wrong_type = self.client.post(
            CLASSIFY, headers={**proxy_header(), "Content-Type": "text/plain"}, content=b"hello"
        )
        self.assertEqual(wrong_type.status_code, 415)

    def test_exact_paths_are_never_read_as_ids(self) -> None:
        # e.g. POST /api/items/delete must not become /api/items/{item_id}.
        for method, path in PUBLIC_REQUESTS:
            if "{" not in path:
                self.assertEqual(operation({"method": method, "path": path}), (method, path))

    def test_delete_bodies_are_bounded(self) -> None:
        allowed = PUBLIC_REQUESTS | {("DELETE", ITEMS + "/{item_id}/classify")}
        with patch.object(public_access, "PUBLIC_REQUESTS", allowed):
            ok = self.client.request("DELETE", CLASSIFY, headers=proxy_header(), json={"confirm": True})
            self.assertEqual(ok.status_code, 200)
            too_large = self.client.request(
                "DELETE",
                CLASSIFY,
                headers={**proxy_header(), "Content-Type": "application/json"},
                content=b"x" * (MAX_JSON_BODY + 1),
            )
            self.assertEqual(too_large.status_code, 413)

    def test_upload_limits_argument_overrides_module_limits(self) -> None:
        limits = {CLASSIFY: 1024}
        client = TestClient(PublicAccess(echo_app(), TOKEN.encode(), upload_limits=limits))
        small = client.post(CLASSIFY, headers=proxy_header(), files={"f": ("a.txt", b"x", "text/plain")})
        self.assertEqual(small.status_code, 200)
        large = client.post(CLASSIFY, headers=proxy_header(), files={"f": ("a.txt", b"x" * 2048, "text/plain")})
        self.assertEqual(large.status_code, 413)

    def test_multipart_only_on_listed_upload_routes(self) -> None:
        files = {"file": ("data.csv", b"a,b\n1,2\n", "text/csv")}
        refused = self.client.post(CLASSIFY, headers=proxy_header(), files=files)
        self.assertEqual(refused.status_code, 415)
        limits = {CLASSIFY: 1024 * 1024}
        with patch.object(public_access, "MULTIPART_LIMITS", limits):
            allowed = self.client.post(CLASSIFY, headers=proxy_header(), files=files)
            self.assertEqual(allowed.status_code, 200)
            too_large = self.client.post(
                CLASSIFY,
                headers=proxy_header(),
                files={"file": ("big.bin", b"x" * (1024 * 1024 + 1), "application/octet-stream")},
            )
            self.assertEqual(too_large.status_code, 413)

    def test_item_upload_limit_is_matched_by_route_template(self) -> None:
        template = ITEMS + "/{item_id}/documents/upload"
        client = TestClient(PublicAccess(echo_app(), TOKEN.encode(), upload_limits={template: 1024}))
        path = ITEMS + "/mm:1001/documents/upload"
        small = client.post(path, headers=proxy_header(), files={"file": ("a.pdf", b"%PDF", "application/pdf")})
        self.assertEqual(small.status_code, 200)
        large = client.post(path, headers=proxy_header(), files={"file": ("a.pdf", b"x" * 2048, "application/pdf")})
        self.assertEqual(large.status_code, 413)

    def test_upload_limits_cover_every_upload_route(self) -> None:
        limits = public_upload_limits()
        self.assertEqual(len(limits), 5)
        for path, limit in limits.items():
            self.assertIn(("POST", path), PUBLIC_REQUESTS)
            self.assertGreater(limit, MULTIPART_OVERHEAD)

    def test_websockets_are_closed(self) -> None:
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(ITEMS, headers=proxy_header()) as websocket:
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
