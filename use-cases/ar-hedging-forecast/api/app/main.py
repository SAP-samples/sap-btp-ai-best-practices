"""FastAPI application entrypoint for the AR Cash Forecast & Hedging Workbench."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from .integrations.local_bindings import load_local_bindings

# Locally, expose vcap-local.json as VCAP_SERVICES before any AI Core client
# is created (no-op on Cloud Foundry, where the platform sets it).
load_local_bindings()

from .db.schema import ensure_hana_ready
from .models.common import HealthResponse
from .agent.chat_runtime import close_chat_runtimes
from .routers import (
    assistant,
    audit,
    consolidation,
    forecasts,
    notifications,
    predictions,
    submissions,
    user_session,
)
from .services.ai_guidance_service import (
    close_agent_runtime,
    register_main_event_loop,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure ARCF_* HANA tables exist and match schema contract before serving traffic."""
    register_main_event_loop(asyncio.get_running_loop())
    try:
        schema = ensure_hana_ready()
        logger.info("Database startup check passed (schema=%s)", schema)
    except Exception as exc:
        logger.error("Database startup check failed: %s", exc)
        # Keep health endpoint responsive while blocking write paths via ensure_hana_ready()
    try:
        yield
    finally:
        register_main_event_loop(None)
        await close_agent_runtime()
        await close_chat_runtimes()


app = FastAPI(
    title="AR Cash Forecast & Hedging Workbench API",
    description="Role-based AR cash receipt forecasting, BP review, Treasury consolidation, and audit trail API.",
    version="2.0.0",
    lifespan=lifespan,
)

origins = []
prod_origin = os.getenv("ALLOWED_ORIGIN")
if prod_origin:
    origins.append(prod_origin)

if os.getenv("APP_ENV") != "production":
    origins.extend(
        [
            "http://localhost:4173",
            "http://localhost:5173",
            "http://localhost:5174",
            "http://localhost:5175",
            "http://127.0.0.1:4173",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:5174",
            "http://127.0.0.1:5175",
        ]
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


@app.get("/api/health")
async def health() -> HealthResponse:
    return HealthResponse.healthy("ar-cash-forecast-api")


app.include_router(user_session.router)
app.include_router(forecasts.router)
app.include_router(submissions.router)
app.include_router(consolidation.router)
app.include_router(notifications.router)
app.include_router(audit.router)
app.include_router(predictions.router)
app.include_router(assistant.router)


@app.get("/")
def read_root():
    return {"message": "AR Cash Forecast & Hedging Workbench API"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, log_level="info")
