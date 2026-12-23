import asyncio
import os
import logging
import socket
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

load_dotenv()

from .errors import new_error_id
from .integrations.service_bindings import BindingConfigurationError
from .markdown_safe import markdown_safe_responses
from .services.metal_composition.job_service import TooManyActiveJobsError
from .services.metal_composition.pdf_limits import PdfLimitError
from .public_access import PublicAccess, proxy_token, public_upload_limits
from .routers import metal_composition, metal_composition_admin, user_session
from .security import AUTH_MODE_PUBLIC
from .models.common import HealthResponse
from .services.metal_composition.config import MetalCompositionSettings, get_settings
from .services.metal_composition.service import (
    get_metal_composition_service,
    warm_metal_composition_service,
)


# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def _wait_for_stop(stop_event: asyncio.Event, timeout_seconds: float) -> bool:
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=timeout_seconds)
        return True
    except asyncio.TimeoutError:
        return False


async def _classification_job_worker_loop(
    stop_event: asyncio.Event,
    *,
    settings: MetalCompositionSettings,
) -> None:
    worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4()}"
    running_tasks: set[asyncio.Task] = set()
    max_concurrency = max(1, int(settings.classification_job_worker_max_concurrency))
    poll_interval_seconds = max(0.1, float(settings.classification_job_poll_interval_seconds))

    logger.info(
        "Starting classification job worker loop with concurrency=%s poll_interval=%ss worker_id=%s",
        max_concurrency,
        poll_interval_seconds,
        worker_id,
    )

    while not stop_event.is_set():
        finished_tasks = {task for task in running_tasks if task.done()}
        for task in finished_tasks:
            running_tasks.discard(task)
            try:
                await task
            except Exception:
                logger.exception("Classification job worker task crashed")

        try:
            while len(running_tasks) < max_concurrency and not stop_event.is_set():
                service = get_metal_composition_service()
                job = await asyncio.to_thread(service.claim_next_classification_job, worker_id)
                if job is None:
                    break
                logger.info("Claimed classification job %s (%s)", job.job_id, job.job_type)
                running_tasks.add(
                    asyncio.create_task(
                        asyncio.to_thread(service.process_claimed_classification_job, job.job_id)
                    )
                )
        except Exception:
            logger.exception(
                "Worker loop failed while claiming jobs (running_tasks=%d) -- will retry next cycle",
                len(running_tasks),
            )

        if running_tasks:
            await _wait_for_stop(stop_event, timeout_seconds=poll_interval_seconds)
            continue

        await _wait_for_stop(stop_event, timeout_seconds=poll_interval_seconds)

    if running_tasks:
        await asyncio.gather(*running_tasks, return_exceptions=True)

    logger.info("Classification job worker loop stopped")

@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    stop_event = asyncio.Event()
    worker_task: asyncio.Task | None = None
    if settings.prewarm_on_startup:
        logger.info("Prewarming metal composition service")
        warm_metal_composition_service()
    worker_task = asyncio.create_task(
        _classification_job_worker_loop(stop_event, settings=settings)
    )
    try:
        yield
    finally:
        stop_event.set()
        if worker_task is not None:
            await worker_task


# Public showcase deployment (manifest-public.yaml, AUTH_MODE=public): no
# sign-in; the PublicAccess middleware below is the API's own guard.
PUBLIC_DEPLOYMENT = (os.getenv("AUTH_MODE") or "").strip().lower() == AUTH_MODE_PUBLIC

# Interactive API docs expose the full route surface; keep them for local
# development only (the deployed apps run with APP_ENV=production).
API_DOCS_ENABLED = os.getenv("APP_ENV", "").strip().lower() != "production" and not PUBLIC_DEPLOYMENT

# Create FastAPI app
app = FastAPI(
    docs_url="/docs" if API_DOCS_ENABLED else None,
    redoc_url="/redoc" if API_DOCS_ENABLED else None,
    openapi_url="/openapi.json" if API_DOCS_ENABLED else None,
    title="Metal Composition Classification API",
    description=(
        "FastAPI backend for product metal composition classification, HTS lookup, "
        "and Section 232 analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

@app.exception_handler(BindingConfigurationError)
async def binding_error_handler(request: Request, error: BindingConfigurationError) -> JSONResponse:
    """Answer 503 when a service binding (AI Core, HANA, XSUAA) is missing or invalid.

    The message names the service and the missing key only, never a
    credential value, so it is safe to return.

    Args:
        request: Incoming request (method and path are logged).
        error: The binding error.

    Returns:
        JSON response with status 503.
    """
    logger.error("Service binding unavailable for %s %s: %s", request.method, request.url.path, error)
    return JSONResponse(status_code=503, content={"detail": str(error)})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, error: Exception) -> JSONResponse:
    """Answer 500 with a fixed message and an error id for unexpected errors.

    The exception text (SQL, paths, provider responses) is logged with the
    id but never returned (finding #59). The id is also sent in the
    ``X-Error-Id`` header so a user can quote it.

    Args:
        request: Incoming request (method and path are logged).
        error: The unhandled exception.

    Returns:
        JSON response with status 500 and ``{"detail", "error_id"}``.
    """
    error_id = new_error_id()
    logger.error(
        "Unhandled error (error_id=%s) for %s %s",
        error_id,
        request.method,
        request.url.path,
        exc_info=error,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error.", "error_id": error_id},
        headers={"X-Error-Id": error_id, **SECURITY_HEADERS},
    )


WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

# Security headers for every API response. The API returns JSON and files
# only, so the CSP forbids everything (no scripts, no framing). HSTS is honoured
# by browsers on the HTTPS Cloud Foundry routes.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
}
# The local Swagger UI loads scripts and styles; it is disabled in production.
DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")


# Registered before the audit middleware so that one stays outermost and adds
# the security headers to rewritten responses too (finding #63).
app.middleware("http")(markdown_safe_responses)


@app.middleware("http")
async def audit_and_secure_responses(request: Request, call_next):
    """Add security headers and log every state-changing call of a known user.

    One ``security_event action=api_write`` line is written per
    POST/PUT/PATCH/DELETE once :func:`app.security.require_user` has set
    ``request.state.user``. The identity comes only from that validated user,
    never from client headers. Bodies, tokens and query strings are not logged.

    Args:
        request: Incoming request.
        call_next: Next ASGI handler.

    Returns:
        The downstream response with security headers added.
    """
    response = await call_next(request)
    if not request.url.path.startswith(DOCS_PATHS):
        for header, value in SECURITY_HEADERS.items():
            response.headers.setdefault(header, value)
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


# CORS. In Cloud Foundry the UI and the API share one origin through the
# Application Router, so no cross-origin access is needed there. Local
# development (Vite dev server on another port calling the API directly)
# allows the localhost origins below. ALLOWED_ORIGIN can add one explicit
# origin when needed.
origins = []
prod_origin = os.getenv("ALLOWED_ORIGIN")
if prod_origin:
    origins.append(prod_origin.strip())
if os.getenv("APP_ENV") != "production":
    origins.extend(
        f"http://{host}:{port}"
        for host in ("localhost", "127.0.0.1")
        for port in (4173, 4174, 4175, 4176, 4177, 5173, 5174, 5175, 5176, 5177)
    )

if origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "X-Requested-With"],
        expose_headers=["Content-Disposition", "X-CSRF-Token"],
    )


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
    return HealthResponse.healthy("api")


# Include routers. /api/health (above) stays open for the Cloud Foundry
# health check; GET /api/me and every business route require a signed-in user.
app.include_router(user_session.router)
app.include_router(
    metal_composition.router,
    prefix="/api/metal-composition",
    tags=["metal-composition"],
)
app.include_router(
    metal_composition_admin.router,
    prefix="/api/metal-composition/admin",
    tags=["metal-composition-admin"],
)
# Public showcase only: added last, so it is the outermost middleware and runs
# before CORS, audit logging and routing. Startup fails (BindingConfigurationError)
# without the section-232-agent-public-proxy binding, so the public API never
# runs unprotected. See docs/public-access.md.
if PUBLIC_DEPLOYMENT:
    app.add_middleware(PublicAccess, token=proxy_token(), upload_limits=public_upload_limits())


@app.get("/")
def read_root():
    return {"message": "Metal Composition Classification API"}


if __name__ == "__main__":
    # Get port from environment (Cloud Foundry sets this)
    port = int(os.getenv("PORT", "8000"))
    host = "0.0.0.0"

    logger.info(f"Starting API server on {host}:{port}")

    # Run server
    import uvicorn

    uvicorn.run("main:app", host=host, port=port, log_level="info")
