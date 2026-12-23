"""Security response headers and CORS settings of the API.

In Cloud Foundry the browser reaches the API only through the SAP Application
Router, which adds the page-level headers (CSP for the UI, HSTS, framing,
referrer policy; ``httpHeaders`` in the manifests). The API adds its own
headers as well, because it can also be called directly on its own route
(the private API answers 401 there, the public API 403) and because the
approuter passes backend headers through:

* ``X-Content-Type-Options: nosniff`` - no MIME sniffing of JSON or downloads.
* ``X-Frame-Options: DENY`` - API responses are never framed.
* ``Referrer-Policy: same-origin``.
* ``Strict-Transport-Security`` - browsers ignore it over plain HTTP, so local
  development is not affected.
* On ``/api/*`` only: ``Content-Security-Policy: default-src 'none';
  frame-ancestors 'none'`` (JSON and file responses never need to load
  anything) and ``Cache-Control: no-store`` (DPP data and user identity are
  not kept in shared or browser caches). The OpenAPI pages (``/docs``) keep
  working because they are outside ``/api``.

A header the route already set is never overwritten.

Usage:
    from app.security_headers import SecurityHeaders, cors_options
    app.add_middleware(SecurityHeaders)
    app.add_middleware(CORSMiddleware, allow_origins=origins, **cors_options())
"""

from __future__ import annotations

from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Added to every HTTP response.
BASE_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"same-origin"),
    (b"strict-transport-security", b"max-age=31536000; includeSubDomains"),
)

# Added to /api/* responses only.
API_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"),
    (b"cache-control", b"no-store"),
)

# Methods and request headers the UI uses (the approuter is same-origin, so
# these matter only for the local Vite dev server on another port).
CORS_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"]
CORS_HEADERS = ["Content-Type", "Authorization", "X-CSRF-Token", "X-Requested-With"]
# Read by the UI to name downloaded files.
CORS_EXPOSED_HEADERS = ["Content-Disposition"]


def cors_options() -> dict[str, Any]:
    """Return the CORS keyword arguments for ``CORSMiddleware``.

    No credentialed CORS: the browser never sends cookies or other
    credentials to the API cross-origin (in Cloud Foundry the approuter holds
    the session and calls are same-origin), and methods and headers are
    explicit instead of ``*``.

    Returns:
        Keyword arguments ``allow_credentials``, ``allow_methods``,
        ``allow_headers`` and ``expose_headers``.
    """

    return {
        "allow_credentials": False,
        "allow_methods": list(CORS_METHODS),
        "allow_headers": list(CORS_HEADERS),
        "expose_headers": list(CORS_EXPOSED_HEADERS),
    }


class SecurityHeaders:
    """ASGI middleware that adds the security headers to HTTP responses.

    Args:
        app: The wrapped ASGI application.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request through and add missing headers to the response start.

        Args:
            scope: ASGI connection scope.
            receive: ASGI receive channel.
            send: ASGI send channel.
        """

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        extra = BASE_HEADERS + (API_HEADERS if scope.get("path", "").startswith("/api/") else ())

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _value in headers}
                headers.extend((name, value) for name, value in extra if name not in present)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
