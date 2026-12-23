"""Restrict anonymous showcase traffic before it reaches the FastAPI routes.

Used only by the public deployment (``manifest-public.yaml``,
``AUTH_MODE=public``, see docs/public-access.md). Nobody signs in there, so
this ASGI middleware is the API's own line of defence, independent of the
Application Router:

1. **Proxy credential.** The public Application Router adds the header
   ``X-Public-Proxy-Token`` with a 32-byte random value read from the
   user-provided binding tagged ``textile-dpp-public-proxy``. The
   browser never sees it. A call made directly to the API route (bypassing the
   router) has no valid value and gets 403. The header is removed before
   routing, so no handler can log or echo it.
2. **Operation allowlist.** Only the method/path pairs in
   :data:`PUBLIC_REQUESTS` are forwarded; everything else gets 404. A parity
   test (``tests/test_public_access.py``) compares the list with the routes of
   the private app, so a new route must be reviewed before it is exposed.
3. **Body bounds.** JSON writes (POST, PUT, PATCH and DELETE) are limited to
   512 KiB. Routes listed in :data:`MULTIPART_LIMITS` (or passed as
   ``upload_limits``) also accept ``multipart/form-data`` up to their own
   limit (for file uploads). Oversized bodies get 413 and unexpected content
   types get 415, before the body is parsed.

``GET /api/health`` is the only call that skips the credential, so the Cloud
Foundry health check keeps working.

Example:
    >>> app.add_middleware(PublicAccess, token=proxy_token())  # doctest: +SKIP
"""

from __future__ import annotations

import re
from hmac import compare_digest

from collections.abc import Mapping

from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .integrations.service_bindings import BindingConfigurationError, get_service_credentials

# Tag of the user-provided service holding {"proxy_token": "<64 hex chars>"}.
PUBLIC_PROXY_TAG = "textile-dpp-public-proxy"
PROXY_HEADER = b"x-public-proxy-token"

# The reviewed operations anonymous visitors may call. Decision recorded in
# docs/public-access.md: FULL PARITY with the private deployment, on the same
# HANA data. Anonymous visitors can therefore also start KG imports, change the
# field-source/criticality settings, upload and confirm quality reports, start
# batch exports, chat with the agent (AI Core cost) and clear the usage history.
# The parity test in tests/unit/test_public_access.py compares this set with
# the private routes, so every new route needs an explicit decision here.
PUBLIC_REQUESTS = frozenset(
    {
        # Platform and session
        ("GET", "/api/health"),
        ("GET", "/api/me"),
        ("GET", "/api/ready"),
        # Knowledge-graph import
        ("POST", "/api/v1/imports"),
        ("GET", "/api/v1/imports/{import_id}"),
        # Portfolio, products and readiness
        ("GET", "/api/v1/products/resolve"),
        ("GET", "/api/v1/products"),
        ("GET", "/api/v1/portfolio/readiness"),
        ("GET", "/api/v1/dpp/{model_id}/readiness"),
        ("GET", "/api/v1/dpp/{model_id}/readiness-comparison"),
        # Field-source, criticality and not-applicable settings
        ("GET", "/api/v1/settings/field-authority"),
        ("PUT", "/api/v1/settings/field-authority"),
        ("PUT", "/api/v1/settings/field-criticality"),
        ("PUT", "/api/v1/settings/field-not-applicable"),
        # DPP reads and exports
        ("GET", "/api/v1/dpp/{model_id}"),
        ("GET", "/api/v1/dpp/{model_id}/fields"),
        ("GET", "/api/v1/dpp/{model_id}/export"),
        ("POST", "/api/v1/dpp/export-batch"),
        ("GET", "/api/v1/dpp/export-batch/{job_id}"),
        ("GET", "/api/v1/dpp/export-batch/{job_id}/download"),
        ("GET", "/api/v1/dpp/{model_id}/fields/{field_id}/history"),
        ("GET", "/api/v1/dpp/{model_id}/related"),
        ("GET", "/api/v1/dpp/{model_id}/quality-reports"),
        # Quality reports (upload -> review -> confirm/reject)
        ("POST", "/api/v1/quality-reports"),
        ("GET", "/api/v1/quality-reports/by-number/{report_number}"),
        ("GET", "/api/v1/quality-reports/by-number/{report_number}/observations"),
        ("GET", "/api/v1/quality-reports/{job_id}"),
        ("PATCH", "/api/v1/quality-reports/{job_id}"),
        ("GET", "/api/v1/quality-reports/{job_id}/draft"),
        ("POST", "/api/v1/quality-reports/{job_id}/confirm"),
        ("POST", "/api/v1/quality-reports/{job_id}/reject"),
        # Token-usage dashboard
        ("GET", "/api/v1/usage/summary"),
        ("DELETE", "/api/v1/usage"),
        ("GET", "/api/v1/usage/by-operation"),
        ("GET", "/api/v1/usage/by-product"),
        ("GET", "/api/v1/usage/timeseries"),
        # Knowledge-graph agent
        ("POST", "/api/v1/kg-agent/invocations"),
        ("DELETE", "/api/v1/kg-agent/contexts/{context_id}"),
    }
)

# One path segment of safe id characters (no slash, no leading dot).
_ID = r"[A-Za-z0-9_-][A-Za-z0-9._:-]{0,127}"
# Exact paths (no "{...}") are matched first. Without this, a literal route
# such as POST /api/items/delete would be read as /api/items/{item_id} and get
# 404 although it is allowed.
_LITERAL_PATHS = frozenset(path for _method, path in PUBLIC_REQUESTS if "{" not in path)
# Concrete paths with ids, mapped to their FastAPI route templates. Generated
# from PUBLIC_REQUESTS, so the list can never drift: every "{name}" becomes one
# safe id segment. Templates with more segments come first.
_ID_PATHS = tuple(
    (re.compile(re.sub(r"\\\{[^/]+?\\\}", _ID, re.escape(template))), template)
    for template in sorted(
        {path for _method, path in PUBLIC_REQUESTS if "{" in path},
        key=lambda template: (-template.count("/"), template),
    )
)

MAX_JSON_BODY = 512 * 1024
# Room for multipart boundaries and small form fields on top of a file limit.
MULTIPART_OVERHEAD = 1024 * 1024
# Upload routes that accept multipart/form-data. Empty here: app.main passes
# upload_limits computed from the same settings the upload routes enforce
# (see public_upload_limits), so the two limits never drift.
MULTIPART_LIMITS: dict[str, int] = {}
# Write methods whose bodies are read and bounded before forwarding. DELETE is
# included: FastAPI handlers may read a JSON body on DELETE (confirmations).
BOUNDED_METHODS = frozenset({"POST", "PATCH", "PUT", "DELETE"})


def public_upload_limits(upload_max_bytes: int, quality_pdf_max_bytes: int) -> dict[str, int]:
    """Return the multipart byte limits of the two upload routes.

    Args:
        upload_max_bytes: ``DPP_UPLOAD_MAX_BYTES``, the combined size limit of
            a KG import bundle (``POST /api/v1/imports``).
        quality_pdf_max_bytes: Size limit of one quality-report PDF
            (``POST /api/v1/quality-reports``).

    Returns:
        Route path -> limit, each with :data:`MULTIPART_OVERHEAD` added for
        boundaries and form fields.
    """
    return {
        "/api/v1/imports": upload_max_bytes + MULTIPART_OVERHEAD,
        "/api/v1/quality-reports": quality_pdf_max_bytes + MULTIPART_OVERHEAD,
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
        upload_limits: Optional multipart limits per route path; defaults to
            the module-level :data:`MULTIPART_LIMITS`.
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
