"""
FastAPI entry point of the Sales Forecast Dashboard API.

Authentication: every /api route except GET /api/health requires a signed-in
user (app.security.require_user). In Cloud Foundry the SAP Application Router
(approuter/) signs users in through XSUAA and forwards their JWT; locally,
AUTH_MODE=local gives the fixed user "local-developer". See
docs/user-authentication.md.

Credentials (AI Core, HANA, XSUAA) come from Cloud Foundry service bindings;
see docs/service-bindings.md.

Run locally:
    cd api && AUTH_MODE=local ../.venv/bin/uvicorn app.main:app --reload --port 8000
"""

import os
import logging

from .env import load_app_env

# Load environment variables from api/.env (no-op on Cloud Foundry, where the
# manifest provides them). Must run before the routers import the agent/HANA code.
load_app_env()

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


from .routers import dma, stores, timeseries, chatbot, regressor, admin, user_session
from .integrations.service_bindings import BindingConfigurationError
from .public_access import PublicAccess, proxy_token
from .security import AUTH_MODE_PUBLIC
from .models.common import HealthResponse

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Public showcase deployment (manifest-public.yaml, docs/public-access.md):
# nobody signs in, the API docs are switched off and the PublicAccess
# middleware (added at the end of this module) guards every request.
PUBLIC_DEPLOYMENT = (os.getenv("AUTH_MODE") or "").strip().lower() == AUTH_MODE_PUBLIC

# Create FastAPI app
app = FastAPI(
    title="Sales Forecast Dashboard API",
    description="FastAPI server providing data endpoints for the Sales Forecast Dashboard",
    version="1.0.0",
    docs_url=None if PUBLIC_DEPLOYMENT else "/docs",
    redoc_url=None if PUBLIC_DEPLOYMENT else "/redoc",
    openapi_url=None if PUBLIC_DEPLOYMENT else "/openapi.json",
)

# Define allowed origins for CORS
origins = []

# Add production UI URL from environment variable if it exists
prod_origin = os.getenv("ALLOWED_ORIGIN")
if prod_origin:
    origins.append(prod_origin)

# Allow localhost for development
if os.getenv("APP_ENV") != "production":
    origins.extend(
        [
            "http://localhost:4173",
            "http://localhost:5173",
            "http://localhost:5174",
            "http://localhost:5175",
            "http://localhost:5176",
            "http://localhost:5177",
            "http://127.0.0.1:4173",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:5174",
            "http://127.0.0.1:5175",
            "http://127.0.0.1:5176",
            "http://127.0.0.1:5177",
        ]
    )

# CORS (finding F22-02440). In Cloud Foundry the UI calls the API same-origin
# through the Application Router, so CORS only matters for the Vite dev server
# (localhost) calling the API directly. No cookies or credentials are ever sent
# cross-origin, so credentials are off and methods/headers are explicit.
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Requested-With", "X-CSRF-Token"],
)


@app.exception_handler(BindingConfigurationError)
async def binding_error_handler(request: Request, error: BindingConfigurationError) -> JSONResponse:
    """Answer 503 when a service binding (AI Core, HANA, XSUAA) is missing or invalid.

    The message of a BindingConfigurationError never contains credential
    values, so it is safe to return to the caller.

    Args:
        request: The failing request (only method and path are logged).
        error: The binding error raised by app.integrations.service_bindings.

    Returns:
        JSONResponse: HTTP 503 with ``{"detail": <message>}``.
    """
    logger.error("Service binding unavailable for %s %s: %s", request.method, request.url.path, error)
    return JSONResponse(status_code=503, content={"detail": str(error)})


# Methods that change state; each one is written to the audit log.
WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


@app.middleware("http")
async def audit_writes(request: Request, call_next):
    """Log one security_event line per state-changing call of an identified user.

    The identity comes only from ``request.state.user``, which
    :func:`app.security.require_user` sets after validating the caller; it is
    never taken from a client header. Bodies, tokens and query strings are not
    logged.

    Args:
        request: Incoming HTTP request.
        call_next: Next ASGI handler in the chain.

    Returns:
        The response of the route, unchanged.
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


def _env_flag(name: str, default: bool = False) -> bool:
    """Return a boolean environment flag from common truthy string values."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _preload_channels_from_env() -> list[str]:
    """Return configured forecast model channels for startup preload logging."""
    return [
        channel.strip()
        for channel in os.getenv("INFERENCE_PRELOAD_CHANNELS", "B&M").split(",")
        if channel.strip()
    ]


@app.on_event("startup")
async def preload_forecast_models() -> None:
    """Preload forecast models at API startup when configured to do so.

    Cloud Foundry sets PRELOAD_FORECAST_MODELS=true so model checkpoint issues
    fail the app fast instead of surfacing later during an agent workflow.
    Local developers can set PRELOAD_FORECAST_MODELS=false to defer loading.
    """
    if not _env_flag("PRELOAD_FORECAST_MODELS", default=False):
        logger.info("Forecast model preload skipped")
        return

    from app.services.inference_cache import warm_inference_cache

    channels = _preload_channels_from_env()
    logger.info("Preloading forecast inference cache for channels=%s", channels)
    warm_inference_cache(channels=channels, run_explainability=False)
    logger.info("Forecast inference cache preload complete")


@app.get("/api/health")
async def health() -> HealthResponse:
    """Health check endpoint for monitoring service availability.

    Used by load balancers, monitoring systems, and health checks to verify
    that the API server is running and responsive.

    Returns:
        HealthResponse: Health check response containing:
            - status: Service health status ("healthy")
            - timestamp: Current Unix timestamp
            - service: Service identifier ("api")
    """
    return HealthResponse.healthy("sales-forecast-api", version="1.0.0")


# Include routers. Every router depends on require_user (signed-in user);
# GET /api/health above stays open for the Cloud Foundry health check.
app.include_router(user_session.router)
app.include_router(dma.router, prefix="/api", tags=["dma"])
app.include_router(stores.router, prefix="/api", tags=["stores"])
app.include_router(timeseries.router, prefix="/api", tags=["timeseries"])
app.include_router(chatbot.router, prefix="/api", tags=["chatbot"])
app.include_router(regressor.router, prefix="/api", tags=["regressor"])
app.include_router(admin.router, prefix="/api", tags=["admin"])


@app.get("/")
def read_root():
    """Return a short welcome message (not under /api; no data)."""
    return {"message": "Welcome to the Sales Forecast Dashboard API!"}


# Public showcase only. Added last, so it is the OUTERMOST middleware and runs
# before CORS, auditing and routing: requests without the Application Router's
# proxy credential get 403, operations outside PUBLIC_REQUESTS get 404.
# proxy_token() raises BindingConfigurationError at import time without the
# public-proxy binding, so the public API never starts unprotected. No route
# accepts multipart uploads, so no upload_limits are passed.
if PUBLIC_DEPLOYMENT:
    app.add_middleware(PublicAccess, token=proxy_token())


if __name__ == "__main__":
    # Get port from environment (Cloud Foundry sets this)
    port = int(os.getenv("PORT", "8000"))
    host = "0.0.0.0"

    logger.info(f"Starting API server on {host}:{port}")

    # Run server
    import uvicorn

    uvicorn.run("main:app", host=host, port=port, log_level="info")
