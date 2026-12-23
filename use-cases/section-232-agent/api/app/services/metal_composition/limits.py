"""Resource limits for uploads, PDF processing, bulk operations and rate limits.

Every value can be overridden with an environment variable named
``METAL_COMPOSITION_<FIELD NAME IN UPPER CASE>``, for example
``METAL_COMPOSITION_MAX_UPLOAD_PDF_BYTES=31457280``. Defaults are sized from
the real data with headroom: Material Master workbook about 11 MB, largest
item PDF 5.3 MB / 20 pages, largest Section 232 PDF 58 pages, largest HTS
chapter CSV 0.8 MB.

The same values are used by the upload handlers (413/422 answers), by the
PDF pipeline (page and page-size caps), by the rate limiter (429 answers) and
by the public deployment's body-size allowlist
(:mod:`app.public_access`), so the limits can never drift apart.

Example:
    >>> limits = get_resource_limits()
    >>> limits.max_upload_pdf_bytes
    26214400
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, fields, replace
from functools import lru_cache

logger = logging.getLogger(__name__)

MB = 1024 * 1024
ENV_PREFIX = "METAL_COMPOSITION_"


@dataclass(frozen=True)
class ResourceLimits:
    """Upper bounds that protect memory, CPU, storage and AI Core spend.

    Attributes:
        max_upload_pdf_bytes: Largest item PDF accepted by the upload route.
        max_pdf_pages_per_document: Largest page count of one PDF (item or Section 232).
        max_diagram_pages_per_item: Total PDF pages analysed for one item.
        max_pdf_page_points: Largest page side in PDF points (72 per inch, 14400 = 200 in).
        max_documents_per_item: Documents that can be assigned to one item.
        section232_max_upload_files: PDFs per Section 232 processing request.
        section232_max_upload_bytes: Largest Section 232 PDF.
        section232_max_upload_total_bytes: All Section 232 PDFs of one request.
        section232_max_source_text_chars: Extracted text kept per Section 232 source.
        hts_catalog_max_upload_files: CSV files per HTS catalog upload (99 chapters + code map).
        hts_catalog_max_upload_bytes: Largest HTS catalog CSV.
        hts_catalog_max_upload_total_bytes: All CSVs of one HTS catalog upload.
        hts_catalog_max_rows_per_file: Rows parsed from one HTS catalog CSV.
        material_master_max_upload_bytes: Largest Material Master workbook upload.
        material_master_max_uncompressed_bytes: Sum of uncompressed zip entries of an .xlsx/.xlsb.
        material_master_max_rows: Rows read from the Material Master sheet.
        section232_max_bulk_review_ids: Candidate ids in one bulk review request.
        classification_history_keep: Classification snapshots kept per item.
        rate_limit_llm_per_minute: LLM / job-starting calls per user per minute.
        rate_limit_llm_per_day: LLM / job-starting calls per user per day.
        rate_limit_uploads_per_minute: Upload calls per user per minute.
        max_active_jobs: Classification jobs queued or running at the same time.
    """

    max_upload_pdf_bytes: int = 25 * MB
    max_pdf_pages_per_document: int = 100
    max_diagram_pages_per_item: int = 200
    max_pdf_page_points: int = 14400
    max_documents_per_item: int = 20
    section232_max_upload_files: int = 10
    section232_max_upload_bytes: int = 20 * MB
    section232_max_upload_total_bytes: int = 50 * MB
    section232_max_source_text_chars: int = 2_000_000
    hts_catalog_max_upload_files: int = 100
    hts_catalog_max_upload_bytes: int = 10 * MB
    hts_catalog_max_upload_total_bytes: int = 50 * MB
    hts_catalog_max_rows_per_file: int = 50_000
    material_master_max_upload_bytes: int = 50 * MB
    material_master_max_uncompressed_bytes: int = 500 * MB
    material_master_max_rows: int = 500_000
    section232_max_bulk_review_ids: int = 1000
    classification_history_keep: int = 5
    rate_limit_llm_per_minute: int = 10
    rate_limit_llm_per_day: int = 200
    rate_limit_uploads_per_minute: int = 20
    max_active_jobs: int = 20


def load_resource_limits(environ: dict[str, str] | None = None) -> ResourceLimits:
    """Build the limits from defaults and ``METAL_COMPOSITION_*`` overrides.

    Args:
        environ: Environment mapping (defaults to ``os.environ``).

    Returns:
        ResourceLimits. Invalid or non-positive overrides are ignored with a
        warning, so a typo never disables a limit.
    """
    environ = os.environ if environ is None else environ
    overrides: dict[str, int] = {}
    for item in fields(ResourceLimits):
        raw = environ.get(ENV_PREFIX + item.name.upper())
        if raw is None or not raw.strip():
            continue
        try:
            value = int(raw.strip())
        except ValueError:
            logger.warning("Ignoring non-integer limit %s%s", ENV_PREFIX, item.name.upper())
            continue
        if value <= 0:
            logger.warning("Ignoring non-positive limit %s%s", ENV_PREFIX, item.name.upper())
            continue
        overrides[item.name] = value
    return replace(ResourceLimits(), **overrides)


@lru_cache(maxsize=1)
def get_resource_limits() -> ResourceLimits:
    """Return the process-wide limits (cached; tests call ``cache_clear``)."""
    return load_resource_limits()
