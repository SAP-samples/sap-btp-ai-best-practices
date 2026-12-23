"""Restrict anonymous showcase traffic before it reaches the FastAPI routes.

Used only by the public deployment (``manifest-public.yaml``,
``AUTH_MODE=public``, see docs/public-access.md). Nobody signs in there, so
this ASGI middleware is the API's own line of defence, independent of the
Application Router:

1. **Proxy credential.** The public Application Router adds the header
   ``X-Public-Proxy-Token`` with a 32-byte random value read from the
   user-provided binding tagged ``ecn-impact-analysis-dashboard-public-proxy``. The
   browser never sees it. A call made directly to the API route (bypassing the
   router) has no valid value and gets 403. The header is removed before
   routing, so no handler can log or echo it.
2. **Operation allowlist.** Only the method/path pairs in
   :data:`PUBLIC_REQUESTS` are forwarded; everything else gets 404. A parity
   test (``tests/test_public_access.py``) compares the list with the routes of
   the private app, so a new route must be reviewed before it is exposed.
3. **Body bounds.** JSON writes (POST, PUT, PATCH, DELETE) are limited to
   512 KiB. The three upload routes (see :func:`multipart_limits`) also accept
   ``multipart/form-data`` up to their configured upload limit plus 1 MiB of
   form overhead. Oversized bodies get 413 and unexpected content types get
   415, before the body is parsed.

Decision recorded in docs/public-access.md: **full parity**. Anonymous
visitors may call every operation of the private app (including history
reset, ECN delete and Settings writes) against the same HANA data.

``GET /api/health`` is the only call that skips the credential, so the Cloud
Foundry health check keeps working.

Example:
    >>> app.add_middleware(PublicAccess, token=proxy_token())  # doctest: +SKIP
"""

from __future__ import annotations

import re
from hmac import compare_digest

from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from collections.abc import Mapping

from app.integrations.service_bindings import BindingConfigurationError, get_service_credentials

# Tag of the user-provided service holding {"proxy_token": "<64 hex chars>"}.
PUBLIC_PROXY_TAG = "ecn-impact-analysis-dashboard-public-proxy"
PROXY_HEADER = b"x-public-proxy-token"

# The reviewed operations anonymous visitors may call. Decision: full parity
# with the private app (docs/public-access.md). The parity test in
# tests/unit/test_public_access.py compares this set with the private routes,
# so every new route needs an explicit decision here.
PUBLIC_REQUESTS = frozenset(
    {
        ("GET", "/api/health"),
        ("GET", "/api/me"),
        # Inbox, ECN detail and evidence reads
        ("GET", "/api/ecns"),
        ("GET", "/api/ecns/{ecn_row_id}"),
        ("GET", "/api/ecns/{ecn_row_id}/snapshot"),
        ("GET", "/api/ecns/{ecn_row_id}/acceptance-plan"),
        ("GET", "/api/ecns/{ecn_row_id}/analysis-stages"),
        ("GET", "/api/ecns/{ecn_row_id}/objects"),
        ("GET", "/api/ecns/{ecn_row_id}/object"),
        ("GET", "/api/ecns/{ecn_row_id}/changes"),
        ("GET", "/api/ecns/{ecn_row_id}/drawing"),
        ("GET", "/api/ecns/{ecn_row_id}/evidence"),
        ("GET", "/api/ecns/{ecn_row_id}/evidence/{evidence_id}"),
        ("GET", "/api/ecns/{ecn_row_id}/rdf-projection"),
        ("GET", "/api/ecns/{ecn_row_id}/reviews"),
        ("GET", "/api/ecns/{ecn_row_id}/versions"),
        ("GET", "/api/analysis-progress"),
        ("GET", "/api/summary-batches/{batch_id}"),
        ("GET", "/api/provider-status"),
        ("GET", "/api/reference-datasets"),
        ("GET", "/api/reference-datasets/{dataset_id}"),
        ("GET", "/api/plant-settings"),
        # Uploads, analysis runs and chat (spend AI Core tokens)
        ("POST", "/api/uploads"),
        ("POST", "/api/summary-batches"),
        ("POST", "/api/summary-batches/{batch_id}/cancel"),
        ("POST", "/api/ecns/{ecn_row_id}/reassess"),
        ("POST", "/api/ecns/{ecn_row_id}/analysis/retry"),
        ("POST", "/api/ecns/{ecn_row_id}/rdf-projection/retry"),
        ("POST", "/api/ecns/{ecn_row_id}/chat"),
        ("POST", "/api/chat"),
        ("POST", "/api/drawing-feasibility/assessments"),
        ("POST", "/api/provider-status/check"),
        # Reviews and destructive or Settings operations (full parity)
        ("POST", "/api/ecns/{ecn_row_id}/reviews"),
        ("POST", "/api/ecns/delete"),
        ("DELETE", "/api/history"),
        ("POST", "/api/reference-datasets"),
        ("DELETE", "/api/reference-datasets/{dataset_id}"),
        ("PUT", "/api/plant-settings"),
    }
)

# One path segment of safe id characters (no slash, no leading dot).
_ID = r"[A-Za-z0-9_-][A-Za-z0-9._:-]{0,127}"
# Exact paths (no id) are matched first, so "/api/ecns/delete" is never read
# as "/api/ecns/{ecn_row_id}".
_LITERAL_PATHS = frozenset(path for _method, path in PUBLIC_REQUESTS if "{" not in path)
# Concrete paths with ids, mapped to their FastAPI route templates. Generated
# from PUBLIC_REQUESTS: every "{name}" becomes one safe id segment. Templates
# with more segments come first; same-length templates never overlap because
# their literal segments differ.
_ID_PATHS = tuple(
    (re.compile(re.sub(r"\\\{[^/]+?\\\}", _ID, re.escape(template))), template)
    for template in sorted(
        {path for _method, path in PUBLIC_REQUESTS if "{" in path},
        key=lambda template: (-template.count("/"), template),
    )
)

MAX_JSON_BODY = 512 * 1024
# Extra room for multipart boundaries and the small form fields.
MULTIPART_OVERHEAD = 1024 * 1024
# Upload routes that accept multipart/form-data, with their byte limit. Filled
# by app.main from the configured upload limits (multipart_limits()); tests may
# patch it. Empty: JSON only.
MULTIPART_LIMITS: dict[str, int] = {}
# Write methods whose bodies are read and bounded before forwarding.
BOUNDED_METHODS = frozenset({"POST", "PATCH", "PUT", "DELETE"})


def multipart_limits(
    max_json_upload_bytes: int,
    max_workbook_upload_bytes: int,
    max_drawing_upload_bytes: int,
) -> dict[str, int]:
    """Return the multipart byte limit of each public upload route.

    Args:
        max_json_upload_bytes: ``MAX_JSON_UPLOAD_BYTES`` (ECN JSON upload).
        max_workbook_upload_bytes: ``MAX_WORKBOOK_UPLOAD_BYTES`` (Settings workbook).
        max_drawing_upload_bytes: ``DRAWING_MAX_UPLOAD_BYTES`` (drawing check).

    Returns:
        Route path -> maximum multipart body size in bytes.
    """
    return {
        "/api/uploads": max_json_upload_bytes + MULTIPART_OVERHEAD,
        "/api/reference-datasets": max_workbook_upload_bytes + MULTIPART_OVERHEAD,
        "/api/drawing-feasibility/assessments": max_drawing_upload_bytes + MULTIPART_OVERHEAD,
    }


def proxy_token() -> bytes:
    """Return the proxy credential from the public-proxy binding.

    Returns:
        The token as ASCII bytes.

    Raises:
        BindingConfigurationError: The binding is missing, ambiguous, or the
            value is not 64 lowercase hex characters. Startup stops, so the
            public API never runs unprotected.
    """
    token = (get_service_credentials(PUBLIC_PROXY_TAG) or {}).get("proxy_token")
    if not isinstance(token, str) or not re.fullmatch("[a-f0-9]{64}", token):
        raise BindingConfigurationError(
            f"Expected one user-provided service tagged '{PUBLIC_PROXY_TAG}' with a valid proxy_token"
        )
    return token.encode("ascii")


def operation(scope: Scope) -> tuple[str, str]:
    """Return the request as ``(method, route template)``.

    Args:
        scope: ASGI HTTP scope.

    Returns:
        Method and path, with concrete ids replaced by the route template so it
        can be looked up in :data:`PUBLIC_REQUESTS`.
    """
    path = scope["path"]
    if path in _LITERAL_PATHS:
        return scope["method"], path
    for pattern, template in _ID_PATHS:
        if pattern.fullmatch(path):
            path = template
            break
    return scope["method"], path


def _media_type(scope: Scope) -> bytes:
    """Return the lower-case media type of the request (without parameters)."""
    for key, value in scope["headers"]:
        if key.lower() == b"content-type":
            return value.split(b";", 1)[0].strip().lower()
    return b""


class PublicAccess:
    """ASGI middleware enforcing the public deployment contract.

    Args:
        app: Downstream ASGI application.
        token: Expected proxy credential from :func:`proxy_token`.
        upload_limits: Optional multipart limits per route; defaults to the
            module-level :data:`MULTIPART_LIMITS`.
    """

    def __init__(
        self, app: ASGIApp, token: bytes, upload_limits: Mapping[str, int] | None = None
    ) -> None:
        """Store the downstream app, the expected credential and upload limits."""
        self.app = app
        self.token = token
        self.upload_limits = upload_limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Forward allowed requests; answer 403/404/413/415 without routing.

        Args:
            scope: ASGI scope.
            receive: ASGI receive callable.
            send: ASGI send callable.
        """
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if operation(scope) not in PUBLIC_REQUESTS:
            await Response(status_code=404)(scope, receive, send)
            return
        if scope["path"] == "/api/health" and scope["method"] == "GET":
            await self.app(scope, receive, send)
            return

        values = [value for key, value in scope["headers"] if key.lower() == PROXY_HEADER]
        if len(values) != 1 or not compare_digest(values[0], self.token):
            await Response(status_code=403)(scope, receive, send)
            return
        # Consume the credential before routing so handlers can never echo it.
        scope = dict(scope, headers=[(k, v) for k, v in scope["headers"] if k.lower() != PROXY_HEADER])

        if scope["method"] in BOUNDED_METHODS:
            await self.forward_bounded(scope, receive, send)
            return
        await self.app(scope, receive, send)

    async def forward_bounded(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Read a write body within its size limit, then forward it once.

        JSON bodies may be up to :data:`MAX_JSON_BODY`. Routes in
        :data:`MULTIPART_LIMITS` also accept ``multipart/form-data`` up to
        their limit. Bodies split into several chunks are counted as a whole.

        Args:
            scope: ASGI scope without the proxy header.
            receive: ASGI receive callable.
            send: ASGI send callable.
        """
        media_type = _media_type(scope)
        limits = MULTIPART_LIMITS if self.upload_limits is None else self.upload_limits
        if scope["path"] in limits and media_type == b"multipart/form-data":
            limit = limits[scope["path"]]
            json_only = False
        else:
            limit = MAX_JSON_BODY
            json_only = True
            if media_type not in {b"application/json", b""}:
                await Response(status_code=415)(scope, receive, send)
                return

        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if chunk and json_only and media_type != b"application/json":
                # A body without a JSON content type is never accepted.
                await Response(status_code=415)(scope, receive, send)
                return
            if len(body) + len(chunk) > limit:
                await Response(status_code=413)(scope, receive, send)
                return
            body.extend(chunk)
            if not event.get("more_body"):
                break

        consumed = False

        async def read_body() -> Message:
            """Return the checked body once, then pass through later events."""
            nonlocal consumed
            if consumed:
                return await receive()
            consumed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, read_body, send)
