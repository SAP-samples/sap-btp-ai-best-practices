"""Restrict anonymous showcase traffic before it reaches the FastAPI routes.

Used only by the public deployment (``manifest-public.yaml``,
``AUTH_MODE=public``, see docs/public-access.md). Nobody signs in there, so
this ASGI middleware is the API's own line of defence, independent of the
Application Router:

1. **Proxy credential.** The public Application Router adds the header
   ``X-Public-Proxy-Token`` with a 32-byte random value read from the
   user-provided binding tagged ``email-price-classifier-public-proxy``. The
   browser never sees it. A call made directly to the API route (bypassing the
   router) has no valid value and gets 403. The header is removed before
   routing, so no handler can log or echo it.
2. **Operation allowlist.** Only the method/path pairs in
   :data:`PUBLIC_REQUESTS` are forwarded; everything else gets 404. A parity
   test (``tests/test_public_access.py``) compares the list with the routes of
   the private app, so a new route must be reviewed before it is exposed.
3. **Body bounds.** JSON writes are limited to 512 KiB. The manual email
   upload route also accepts ``multipart/form-data`` up to the attachment
   limits of :mod:`app.price_changes.attachments`. Oversized bodies get 413 and
   unexpected content types get 415, before the body is parsed.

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

from .integrations.service_bindings import BindingConfigurationError, get_service_credentials
from .price_changes.attachments import MAX_ATTACHMENT_BYTES, MAX_ATTACHMENTS_PER_EMAIL

# Tag of the user-provided service holding {"proxy_token": "<64 hex chars>"}.
PUBLIC_PROXY_TAG = "email-price-classifier-public-proxy"
PROXY_HEADER = b"x-public-proxy-token"

# Full parity with the private deployment (decision recorded in
# docs/public-access.md). Review every new route before adding it here.
PUBLIC_REQUESTS = frozenset(
    {
        ("GET", "/api/health"),
        ("GET", "/api/me"),
        ("POST", "/api/emails/fetch-new"),
        ("POST", "/api/emails/manual"),
        ("POST", "/api/emails/manual-with-attachments"),
        ("POST", "/api/processing-runs"),
        ("GET", "/api/processing-runs/{processing_run_id}"),
        ("GET", "/api/email-attachments/{attachment_id}/download"),
        ("GET", "/api/price-change-drafts"),
        ("GET", "/api/price-change-history"),
        ("DELETE", "/api/price-change-history"),
        ("PATCH", "/api/price-change-drafts/{draft_id}"),
        ("POST", "/api/price-change-drafts/{draft_id}/approve"),
        ("POST", "/api/price-change-drafts/{draft_id}/reject"),
    }
)

# One path segment of safe id characters (no slash, no leading dot).
_ID = r"[A-Za-z0-9_-][A-Za-z0-9._:-]{0,127}"
# Concrete paths with ids, mapped to their FastAPI route templates.
_ID_PATHS = (
    (re.compile(rf"/api/processing-runs/{_ID}"), "/api/processing-runs/{processing_run_id}"),
    (re.compile(rf"/api/email-attachments/{_ID}/download"), "/api/email-attachments/{attachment_id}/download"),
    (re.compile(rf"/api/price-change-drafts/{_ID}/approve"), "/api/price-change-drafts/{draft_id}/approve"),
    (re.compile(rf"/api/price-change-drafts/{_ID}/reject"), "/api/price-change-drafts/{draft_id}/reject"),
    (re.compile(rf"/api/price-change-drafts/{_ID}"), "/api/price-change-drafts/{draft_id}"),
)

MAX_JSON_BODY = 512 * 1024
MULTIPART_PATH = "/api/emails/manual-with-attachments"
# All attachments at their maximum size plus 1 MiB for the form fields.
MAX_MULTIPART_BODY = MAX_ATTACHMENTS_PER_EMAIL * MAX_ATTACHMENT_BYTES + 1024 * 1024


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
    """

    def __init__(self, app: ASGIApp, token: bytes) -> None:
        """Store the downstream app and the expected credential."""
        self.app = app
        self.token = token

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

        if scope["method"] in {"POST", "PATCH", "PUT"}:
            await self.forward_bounded(scope, receive, send)
            return
        await self.app(scope, receive, send)

    async def forward_bounded(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Read a write body within its size limit, then forward it once.

        JSON bodies may be up to :data:`MAX_JSON_BODY`. Only
        :data:`MULTIPART_PATH` also accepts ``multipart/form-data``, up to
        :data:`MAX_MULTIPART_BODY`. Bodies split into several chunks are
        counted as a whole.

        Args:
            scope: ASGI scope without the proxy header.
            receive: ASGI receive callable.
            send: ASGI send callable.
        """
        media_type = _media_type(scope)
        if scope["path"] == MULTIPART_PATH and media_type == b"multipart/form-data":
            limit = MAX_MULTIPART_BODY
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
