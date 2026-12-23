import os
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from .integrations.service_bindings import BindingConfigurationError
from .public_access import PublicAccess, proxy_token
from .routers import price_changes, user_session
from .security import AUTH_MODE_PUBLIC
from .models.common import HealthResponse


# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Public showcase deployment (manifest-public.yaml, docs/public-access.md):
# nobody signs in, so the interactive API docs are switched off and the
# PublicAccess middleware below restricts every request.
PUBLIC_DEPLOYMENT = (os.getenv("AUTH_MODE") or "").strip().lower() == AUTH_MODE_PUBLIC

# Create FastAPI app
app = FastAPI(
    title="SAP PoC Template",
    description="FastAPI server providing integration endpoints for SAP PoC Template",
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
            "http://127.0.0.1:5173",
            "http://127.0.0.1:5174",
            "http://127.0.0.1:5175",
            "http://127.0.0.1:5176",
            "http://127.0.0.1:5177",
            # "*"
        ]
    )

# Add CORS middleware for cross-origin requests from UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Added last so it runs first (outermost), before CORS and routing. Startup
# fails when the public-proxy binding is missing, so the public API never runs
# without its proxy credential check.
if PUBLIC_DEPLOYMENT:
    app.add_middleware(PublicAccess, token=proxy_token())


@app.exception_handler(BindingConfigurationError)
async def binding_configuration_error_handler(request: Request, error: BindingConfigurationError) -> JSONResponse:
    """Answer 503 when a required service binding is missing or malformed.

    The message names the service and the missing key only (never a credential
    value), so it is safe to return and log.

    Args:
        request: Request that needed the binding.
        error: Binding error raised by app.integrations.service_bindings.

    Returns:
        JSON 503 response with the safe message.
    """
    logger.error("Service binding unavailable for %s %s: %s", request.method, request.url.path, error)
    return JSONResponse(status_code=503, content={"detail": str(error)})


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


# Include routers. Both require a signed-in user (app.security.require_user);
# /api/health and / stay open for Cloud Foundry health checks.
app.include_router(user_session.router)
app.include_router(price_changes.router, prefix="/api", tags=["price-changes"])


@app.get("/")
def read_root():
    return {"message": "Welcome to the FastAPI backend!"}


if __name__ == "__main__":
    # Get port from environment (Cloud Foundry sets this)
    port = int(os.getenv("PORT", "8000"))
    host = "0.0.0.0"

    logger.info(f"Starting API server on {host}:{port}")

    # Run server
    import uvicorn

    uvicorn.run("main:app", host=host, port=port, log_level="info")
