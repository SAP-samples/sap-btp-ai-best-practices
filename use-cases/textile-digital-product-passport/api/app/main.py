"""FastAPI entry point for the DPP knowledge-graph backend."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from gen_ai_hub.proxy.native.openai import AsyncOpenAI

from app.agents.kg.config import load_config
from app.agents.kg.memory import HanaConversationStore
from app.agents.kg.router import router as kg_agent_router
from app.agents.kg.runtime import AgentRuntime
from app.agents.kg.service import KGAgentService
from app.agents.kg.tools import API_FIRST_KG_TOOLS
from app.config import Settings, get_settings
from app.kg.domain import ImportStatus
from app.kg.export.service import ExportBackend
from app.kg.hana import HanaRepository
from app.kg.quality.service import QualityBackend
from app.kg.service import KnowledgeGraphBackend
from app.kg.uploads import cleanup_staged_quality_upload
from app.observability.usage_sink import register_usage_sink
from app.routers.kg import router as kg_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _cors_origins(settings: Settings) -> list[str]:
    """Return the configured production origin plus local development origins."""

    origins = [settings.allowed_origin] if settings.allowed_origin else []
    if settings.app_env != "production":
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
            ]
        )
    return origins


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Bootstrap HANA, document extraction, the KG agent, and interrupted imports."""

    settings = get_settings()
    repository = HanaRepository(settings)
    llm_client = None
    backend = None
    quality_backend = None
    export_backend = None
    kg_agent_service = None
    recovery_tasks: list[asyncio.Task[None]] = []

    if settings.hana_configured:
        try:
            await asyncio.to_thread(repository.ensure_ready)
            # Persist every emitted LLM usage event to HANA in addition to the
            # stdout Cloud Logging line. Best-effort: the sink swallows failures
            # so a DB hiccup never breaks a model call or the stdout event.
            register_usage_sink(repository.record_llm_usage)
            try:
                llm_client = AsyncOpenAI()
            except Exception as error:
                logger.warning(
                    "SAP Gen AI Hub client is unavailable: %s",
                    type(error).__name__,
                )
            backend = KnowledgeGraphBackend(settings, repository)
            quality_backend = QualityBackend(
                settings,
                repository,
                llm_client,
                # Portfolio readiness reads the quality-report view; refresh it.
                on_committed=backend.reads.clear_portfolio_cache,
            )
            export_backend = ExportBackend(settings, repository, backend.reads)
            try:
                agent_config = (
                    Path(__file__).parent
                    / "agents"
                    / "kg"
                    / "config"
                    / "agent.yaml"
                )
                memory = HanaConversationStore(
                    load_config(agent_config).memory,
                    repository.connection,
                    repository.ensure_ready,
                )
                runtime = await AgentRuntime.create(
                    agent_config,
                    model_provider=settings.kg_agent_provider,
                    model_name=settings.kg_agent_model,
                    fallback_model_provider=settings.kg_agent_fallback_provider,
                    fallback_model_name=settings.kg_agent_fallback_model,
                    extra_tools=API_FIRST_KG_TOOLS,
                    memory=memory,
                )
                kg_agent_service = KGAgentService(backend, runtime)
            except Exception:
                logger.exception(
                    "Knowledge-graph agent bootstrap failed; its route remains unavailable"
                )
            interrupted = await asyncio.to_thread(
                repository.requeue_interrupted_imports
            )
            recovery_tasks = [
                asyncio.create_task(asyncio.to_thread(backend.run_import, import_id))
                for import_id in interrupted
            ]
            # Staged paths are not persisted, so fail both QUEUED and RUNNING
            # jobs left by a restart and remove any surviving temporary files.
            interrupted_quality = await asyncio.to_thread(
                repository.requeue_interrupted_quality_jobs
            )
            for job_id in interrupted_quality:
                try:
                    await asyncio.to_thread(
                        repository.complete_quality_job,
                        job_id,
                        ImportStatus.FAILED,
                        error_message=(
                            "Quality report ingestion was interrupted by a restart; "
                            "re-upload the report"
                        ),
                    )
                finally:
                    try:
                        await asyncio.to_thread(
                            cleanup_staged_quality_upload, job_id
                        )
                    except Exception:
                        logger.exception(
                            "Could not clean interrupted quality staging for job %s",
                            job_id,
                        )
            # A batch export's zip is staged on local disk and lost on restart,
            # so any job left RUNNING/QUEUED is unrecoverable; fail it cleanly.
            interrupted_exports = await asyncio.to_thread(
                repository.requeue_interrupted_export_jobs
            )
            for job_id in interrupted_exports:
                try:
                    await asyncio.to_thread(
                        repository.complete_export_job,
                        job_id,
                        ImportStatus.FAILED,
                        error_message=(
                            "Batch export was interrupted by a restart; "
                            "re-run the export"
                        ),
                    )
                except Exception:
                    logger.exception(
                        "Could not fail interrupted export job %s", job_id
                    )
        except Exception:
            logger.exception("HANA bootstrap failed; readiness remains false")
    else:
        logger.warning("HANA credentials are not configured")

    app.state.backend = backend
    app.state.quality_backend = quality_backend
    app.state.export_backend = export_backend
    app.state.repository = repository
    app.state.llm_client = llm_client
    app.state.kg_agent_service = kg_agent_service
    app.state.recovery_tasks = recovery_tasks
    try:
        yield
    finally:
        register_usage_sink(None)
        if recovery_tasks:
            await asyncio.gather(*recovery_tasks, return_exceptions=True)
        if kg_agent_service is not None:
            await kg_agent_service.aclose()
        if llm_client is not None:
            await llm_client.close()


def create_app() -> FastAPI:
    """Create the configured DPP FastAPI application."""

    settings = get_settings()
    application = FastAPI(
        title="DPP Knowledge Graph",
        description="Versioned HANA RDF ingestion and governed DPP query API",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(settings),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(kg_router)
    application.include_router(kg_agent_router)
    return application


app = create_app()


@app.get("/api/health")
async def health() -> dict[str, object]:
    """Return process liveness without contacting an external dependency."""

    return {
        "status": "healthy",
        "service": "dpp-kg-api",
        "version": app.version,
        "timestamp": time.time(),
    }


@app.get("/api/ready")
async def readiness() -> JSONResponse:
    """Return HANA release readiness and optional LLM availability."""

    backend = getattr(app.state, "backend", None)
    if backend is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "hana": {"connected": False},
                "llm_configured": False,
                "kg_agent_configured": False,
            },
        )
    try:
        hana = await asyncio.to_thread(backend.repository.health)
    except Exception as error:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "hana": {
                    "connected": False,
                    "error": type(error).__name__,
                },
                "llm_configured": getattr(app.state, "llm_client", None) is not None,
                "kg_agent_configured": getattr(
                    app.state, "kg_agent_service", None
                )
                is not None,
            },
        )
    ready = bool(hana.get("active_import_id"))
    return JSONResponse(
        status_code=200 if ready else 503,
        content=jsonable_encoder(
            {
                "status": "ready" if ready else "not_ready",
                "hana": hana,
                "llm_configured": getattr(app.state, "llm_client", None) is not None,
                "kg_agent_configured": getattr(
                    app.state, "kg_agent_service", None
                )
                is not None,
            }
        ),
    )


@app.get("/")
async def root() -> dict[str, str]:
    """Return a minimal service identity response."""

    return {"service": "DPP Knowledge Graph API"}


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        log_level="info",
    )
