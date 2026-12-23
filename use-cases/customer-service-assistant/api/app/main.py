"""FastAPI application of the Customer Service Assistant API.

Wiring:

* ``/api/health`` stays open for the Cloud Foundry health check.
* ``GET /api/me`` (``routers/user_session.py``) reports the signed-in user and
  serves the Application Router CSRF token fetch.
* Every document-request route requires a signed-in user
  (``Depends(require_user)`` on the router, see ``app/security.py``).
* At startup the API checks the HANA tables in the binding's schema and
  creates the missing ones (``app/document_requests/schema.py``). When HANA
  is not reachable then, the app still starts (health check keeps working)
  and the first request that needs HANA runs the check.
* A missing or invalid service binding answers 503 with a value-free message.
* Each state-changing call (POST/PUT/PATCH/DELETE) of an identified user is
  written to the log as ``security_event action=api_write`` (no bodies, no
  tokens), so every change is attributable.
* Public showcase deployment only (``AUTH_MODE=public``, manifest-public.yaml):
  API docs are off and the ``PublicAccess`` middleware (``app/public_access.py``)
  is installed last, so it runs first: proxy credential, operation allowlist
  and body limits. Startup fails without the public-proxy binding.

Run locally (no BTP sign-in, fixed user ``local-developer``):
    cd api && AUTH_MODE=local ../.venv/bin/python -m uvicorn app.main:app --reload
"""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# api/.env holds only non-secret settings (models, Gmail destination name,
# fetch window, AUTH_MODE for local runs). Credentials come from Cloud Foundry
# service bindings.
load_dotenv()

from .document_requests.schema import ensure_schema
from .integrations.hana_db import get_hana_engine, hana_connection
from .integrations.service_bindings import BindingConfigurationError
from .models.common import HealthResponse
from .public_access import PublicAccess, proxy_token
from .routers import document_requests, user_session
from .security import AUTH_MODE_PUBLIC

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
PUBLIC_DEPLOYMENT = (os.getenv("AUTH_MODE") or "").strip().lower() == AUTH_MODE_PUBLIC


def check_hana_tables() -> bool:
    """Create missing HANA tables and columns in the bound schema.

    Returns:
        True when the check ran, False when HANA was not reachable or not
        bound (logged as a warning; the first request retries the check).
    """
    try:
        with hana_connection(get_hana_engine()) as connection:
            ensure_schema(connection)
        return True
    except BindingConfigurationError as error:
        logger.warning("HANA table check skipped: %s", error)
    except Exception as error:  # noqa: BLE001 - startup must not fail on a database outage
        logger.warning("HANA table check failed at startup (%s); retrying on first use", type(error).__name__)
    return False


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Check the HANA tables before serving requests.

    Args:
        _app: The FastAPI application (unused).

    Yields:
        None while the application runs.
    """
    await run_in_threadpool(check_hana_tables)
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Customer Service Assistant",
    description="API that turns customer shipment-document and order-status emails into reviewable reply drafts",
    version="1.0.0",
    docs_url=None if PUBLIC_DEPLOYMENT else "/docs",
    redoc_url=None if PUBLIC_DEPLOYMENT else "/redoc",
    openapi_url=None if PUBLIC_DEPLOYMENT else "/openapi.json",
)

# CORS only matters for local development, where the Vite dev server calls the
# API directly. Deployed, the browser talks to the Application Router only
# (same origin) and the router calls the API server-side.
origins: list[str] = []
prod_origin = os.getenv("ALLOWED_ORIGIN")
if prod_origin:
    origins.append(prod_origin)
if os.getenv("APP_ENV") != "production":
    origins.extend(
        [
            "http://localhost:4173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://127.0.0.1:5173",
        ]
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def audit_writes(request: Request, call_next):
    """Log each state-changing call made by an identified user.

    The identity comes only from ``request.state.user``, which
    ``require_user`` sets after validating the token; client headers are never
    trusted for it. Bodies, tokens and query strings are not logged.

    Args:
        request: Incoming request.
        call_next: Next ASGI handler.

    Returns:
        The response of the route.
    """
    response = await call_next(request)
    user = getattr(request.state, "user", None)
    if request.method in WRITE_METHODS and user is not None:
        logger.info(
            "security_event action=api_write user=%s method=%s path=%s status=%s",
            user.user_id,
            request.method,
            request.url.path,
            response.status_code,
        )
    return response


@app.exception_handler(BindingConfigurationError)
async def binding_configuration_error_handler(request: Request, exc: BindingConfigurationError) -> JSONResponse:
    """Answer 503 when a required service binding is missing or invalid.

    ``BindingConfigurationError`` messages name the service and the missing
    key, never a credential value, so they are safe to return.

    Args:
        request: Incoming request (only method and path are logged).
        exc: Binding error raised while building a client or engine.

    Returns:
        JSONResponse with status 503 and the value-free message.
    """
    logger.error("Service binding unavailable for %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/api/health")
async def health() -> HealthResponse:
    """Unauthenticated health check for Cloud Foundry and monitoring.

    Returns:
        HealthResponse with status "healthy", a timestamp and the service id "api".
    """
    return HealthResponse.healthy("api")


app.include_router(user_session.router)
app.include_router(
    document_requests.router,
    prefix="/api/document-requests",
    tags=["document-requests"],
)

# Public showcase only. Added after every other middleware, so it runs first.
# The app has no upload routes, so only JSON bodies are accepted.
if PUBLIC_DEPLOYMENT:
    app.add_middleware(PublicAccess, token=proxy_token())


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    logger.info("Starting API server on 0.0.0.0:%s", port)
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, log_level="info")
