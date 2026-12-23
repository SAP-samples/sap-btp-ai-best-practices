"""Administrative FastAPI router for metal composition data setup."""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from pathlib import Path
from threading import Lock
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from ..errors import new_error_id
from ..models.metal_composition import ClassificationResetResponse, MaterialMasterHanaRefreshResponse
from ..rate_limit import limit_uploads
from ..security import require_user
from ..services.metal_composition.config import MetalCompositionSettings, get_settings
from ..services.metal_composition.limits import get_resource_limits
from ..services.metal_composition.hana_refresh import (
    MaterialMasterHanaRefreshError,
    MaterialMasterWorkbookLoadError,
    refresh_metal_composition_hana,
)
from ..services.metal_composition.service import get_metal_composition_service
from .upload_guards import read_upload_limited, validate_workbook_archive
from ..services.metal_composition.workbook_format import (
    is_supported_material_master_workbook,
    supported_material_master_workbook_description,
)


logger = logging.getLogger(__name__)

# Every route requires a signed-in user ($XSAPPNAME.User); see app/security.py.
router = APIRouter(dependencies=[Depends(require_user)])
_REFRESH_LOCK = Lock()


def _safe_upload_filename(filename: str) -> str:
    basename = Path(filename or "material-master.xlsb").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._")
    return cleaned or "material-master.xlsb"


def _store_uploaded_workbook(
    *,
    settings: MetalCompositionSettings,
    filename: str,
    content: bytes,
) -> Path:
    upload_dir = settings.cache_dir / "material_master_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"{uuid.uuid4().hex}_{_safe_upload_filename(filename)}"
    stored_path.write_bytes(content)
    return stored_path


def invalidate_metal_composition_service_cache() -> None:
    """Invalidate the singleton service so future requests reload HANA-backed data."""

    cache_clear = getattr(get_metal_composition_service, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()


def reset_classification_state_after_material_master_refresh() -> ClassificationResetResponse:
    """Clear classification state that is indexed by the previous Material Master dataset.

    Returns:
        ClassificationResetResponse: Counts for saved snapshots cleared and active
        classification jobs cancelled.
    """

    return get_metal_composition_service().reset_classifications()


@router.post(
    "/material-master/refresh-hana",
    response_model=MaterialMasterHanaRefreshResponse,
    dependencies=[Depends(limit_uploads)],
)
async def refresh_material_master_hana(
    file: UploadFile = File(...),
    source_path: Optional[str] = Form(None),
) -> MaterialMasterHanaRefreshResponse:
    """Upload a Material Master workbook and refresh the configured HANA serving table.

    The upload is bounded (size and uncompressed zip size), stored under a
    random name only for the duration of the refresh, and deleted afterwards,
    so repeated refreshes never accumulate files. The response never contains
    server file paths.
    """

    filename = file.filename or "material-master.xlsb"
    if not is_supported_material_master_workbook(filename):
        detail = (
            "Uploaded Material Master file must be a "
            f"{supported_material_master_workbook_description()} workbook."
        )
        raise HTTPException(status_code=422, detail=detail)
    if not _REFRESH_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A Material Master HANA refresh is already running.")

    stored_path: Optional[Path] = None
    try:
        limits = get_resource_limits()
        content = await read_upload_limited(file, limits.material_master_max_upload_bytes, label="workbook")
        if not content:
            raise HTTPException(status_code=422, detail="Uploaded Material Master file is empty.")
        validate_workbook_archive(content, filename, limits)

        settings = get_settings()
        try:
            stored_path = await asyncio.to_thread(
                _store_uploaded_workbook,
                settings=settings,
                filename=filename,
                content=content,
            )
            refresh_payload = await asyncio.to_thread(
                refresh_metal_composition_hana,
                stored_path,
                settings=settings,
            )
            reset_payload = await asyncio.to_thread(reset_classification_state_after_material_master_refresh)
        except MaterialMasterWorkbookLoadError as exc:
            error_id = new_error_id()
            logger.warning("Material Master workbook rejected (error_id=%s)", error_id, exc_info=exc.__cause__ or exc)
            raise HTTPException(status_code=422, detail=f"{exc} (error id {error_id})") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=422, detail="The uploaded Material Master workbook was not found.") from exc
        except MaterialMasterHanaRefreshError as exc:
            error_id = new_error_id()
            logger.error("Material Master HANA refresh failed (error_id=%s)", error_id, exc_info=exc.__cause__ or exc)
            raise HTTPException(status_code=503, detail=f"{exc} (error id {error_id})") from exc
        except OSError as exc:
            logger.exception("Failed to store uploaded Material Master workbook")
            raise HTTPException(status_code=500, detail="Failed to store the uploaded Material Master workbook.") from exc
        except Exception as exc:  # noqa: BLE001 - keep admin API errors bounded
            logger.exception("Unexpected Material Master HANA refresh failure")
            raise HTTPException(status_code=500, detail="Failed to refresh Material Master HANA table.") from exc

        invalidate_metal_composition_service_cache()
        return MaterialMasterHanaRefreshResponse(
            status="completed",
            uploaded_filename=filename,
            uploaded_size_bytes=len(content),
            source_path=source_path,
            sheet_name=str(refresh_payload["sheet_name"]),
            hana_schema=str(refresh_payload["hana_schema"]),
            hana_table=str(refresh_payload["hana_table"]),
            source_row_count=int(refresh_payload["source_row_count"]),
            prepared_row_count=int(refresh_payload["prepared_row_count"]),
            refresh_result=dict(refresh_payload.get("refresh_result") or {}),
            cleared_classification_count=int(reset_payload.cleared_classification_count),
            cancelled_job_count=int(reset_payload.cancelled_job_count),
            service_cache_invalidated=True,
        )
    finally:
        if stored_path is not None:
            stored_path.unlink(missing_ok=True)
        _REFRESH_LOCK.release()
