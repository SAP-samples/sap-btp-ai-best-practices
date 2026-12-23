"""Admin API routes for maintenance operations."""

import logging
import threading
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from ..errors import log_error
from ..security import require_user
from ..services.memory_monitor import build_memory_snapshot

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(require_user)],
)


class RegenerateResponse(BaseModel):
    """Response model for data regeneration."""
    status: str
    message: str
    details: Optional[dict] = None


class RegenerateStatusResponse(BaseModel):
    """Response model for regeneration status check."""
    is_running: bool
    last_run: Optional[str] = None
    last_result: Optional[dict] = None


# Track regeneration state
_regeneration_state = {
    "is_running": False,
    "last_run": None,
    "last_result": None,
}

# Held for the whole duration of one regeneration. Acquired without blocking
# by the endpoint, so two concurrent calls can never both start a run (the
# former check-then-set on "is_running" let them; finding F22-02431).
_regeneration_lock = threading.Lock()


def _run_regeneration(skip_timeseries: bool = False):
    """Run the data regeneration and release the regeneration lock afterwards.

    The caller must already hold ``_regeneration_lock``. Errors are logged
    with a reference id; the stored result exposes only that id, never the
    exception text (finding F22-02410).

    Args:
        skip_timeseries: Skip timeseries file generation (faster, for testing).
    """
    global _regeneration_state

    from datetime import datetime
    from ..scripts.regenerate_dashboard_data import regenerate_data

    _regeneration_state["is_running"] = True
    _regeneration_state["last_run"] = datetime.now().isoformat()

    try:
        logger.info("Starting data regeneration from API call...")
        result = regenerate_data(
            skip_timeseries=skip_timeseries,
            verbose=True
        )
        _regeneration_state["last_result"] = result
        logger.info(f"Data regeneration completed: {result}")
    except Exception as e:
        reference = log_error(logger, "Data regeneration failed", e)
        _regeneration_state["last_result"] = {
            "status": "error",
            "error": f"Data regeneration failed (reference {reference})",
        }
    finally:
        _regeneration_state["is_running"] = False
        _regeneration_lock.release()


@router.post("/regenerate-data", response_model=RegenerateResponse)
async def regenerate_dashboard_data(
    background_tasks: BackgroundTasks,
    skip_timeseries: bool = Query(
        False,
        description="Skip timeseries file generation (faster, for testing)"
    ),
    sync: bool = Query(
        False,
        description="Run synchronously instead of in background (blocks until complete)"
    ),
):
    """
    Regenerate all dashboard data from SAP HANA.

    This endpoint triggers the data regeneration script that:
    - Loads 2025 and 2024 predictions from HANA
    - Computes YoY sales changes for traffic light colors
    - Generates stores.json, dma_summary.json, and timeseries files

    By default, runs in the background and returns immediately.
    Use sync=true to wait for completion (may timeout for large datasets).
    """
    global _regeneration_state

    # Atomically claim the single regeneration slot (released by _run_regeneration).
    if not _regeneration_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Data regeneration is already in progress. Check /admin/regenerate-status for updates."
        )

    if sync:
        # Run synchronously, in a worker thread so the event loop keeps
        # serving other requests (finding F22-02416).
        logger.info("Running data regeneration synchronously...")
        await run_in_threadpool(_run_regeneration, skip_timeseries)

        result = _regeneration_state["last_result"]
        if result and result.get("status") == "error":
            raise HTTPException(status_code=500, detail=result.get("error", "Unknown error"))

        return RegenerateResponse(
            status="completed",
            message="Data regeneration completed successfully",
            details=result
        )
    else:
        # Run in background
        background_tasks.add_task(_run_regeneration, skip_timeseries)

        return RegenerateResponse(
            status="started",
            message="Data regeneration started in background. Check /admin/regenerate-status for progress.",
            details={"skip_timeseries": skip_timeseries}
        )


@router.get("/regenerate-status", response_model=RegenerateStatusResponse)
async def get_regeneration_status():
    """
    Check the status of data regeneration.

    Returns whether a regeneration is currently running,
    when the last regeneration was started, and its result.
    """
    return RegenerateStatusResponse(
        is_running=_regeneration_state["is_running"],
        last_run=_regeneration_state["last_run"],
        last_result=_regeneration_state["last_result"]
    )


@router.get("/memory")
async def get_memory_snapshot() -> dict:
    """
    Return current API memory diagnostics.

    The snapshot includes process RSS/USS metrics, active chatbot session
    counts, retained scenario/prediction DataFrame sizes, stored report JSON
    sizes, and garbage collector counters. Use this before and after local or
    Cloud Foundry reproduction steps to locate memory growth.

    Returns:
        dict: JSON-safe memory diagnostics for the running API process.
    """
    return build_memory_snapshot()
