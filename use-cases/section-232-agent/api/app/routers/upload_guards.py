"""Bounded reading and validation of uploaded files for the API routers.

Every upload route reads files through these helpers instead of
``await upload.read()``, so a request can never load an unbounded file into
memory or push an oversized/malformed document into PDF parsing, HANA or an
LLM call. Limits come from
:class:`app.services.metal_composition.limits.ResourceLimits`.

HTTP answers:

* 413 - a file or the whole request is larger than its limit,
* 422 - wrong type, malformed content, too many pages/files, page too large.

Example:
    >>> files = await read_pdf_uploads(request, max_files=10, max_file_bytes=20 * MB,  # doctest: +SKIP
    ...                                max_total_bytes=50 * MB, limits=get_resource_limits())
"""

from __future__ import annotations

import io
import zipfile
from typing import List, Tuple

from fastapi import HTTPException, Request, UploadFile
from starlette.datastructures import FormData

from ..services.metal_composition.limits import ResourceLimits
from ..services.metal_composition.pdf_limits import PdfLimitError, check_pdf_bytes

CHUNK_SIZE = 1024 * 1024
# Small form fields (flags such as include_token_usage) allowed next to files.
MAX_FORM_FIELDS = 20
ZIP_MAGIC = b"PK\x03\x04"


def reject_oversized_request(request: Request, max_total_bytes: int) -> None:
    """Answer 413 before parsing when ``Content-Length`` is already too large.

    Args:
        request: Incoming request.
        max_total_bytes: Largest accepted body (files plus form overhead).

    Raises:
        HTTPException: 413 when the declared body size exceeds the limit.
    """
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_total_bytes:
        raise HTTPException(status_code=413, detail="The upload is too large.")


async def read_upload_limited(upload: UploadFile, max_bytes: int, *, label: str = "file") -> bytes:
    """Read an uploaded file in chunks, refusing it once it exceeds ``max_bytes``.

    Args:
        upload: Uploaded file.
        max_bytes: Largest accepted size in bytes.
        label: Name used in the error message.

    Returns:
        File content.

    Raises:
        HTTPException: 413 when the file is larger than ``max_bytes``.
    """
    buffer = bytearray()
    while True:
        chunk = await upload.read(CHUNK_SIZE)
        if not chunk:
            break
        if len(buffer) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"The {label} is larger than the limit of {max_bytes // (1024 * 1024)} MB.",
            )
        buffer.extend(chunk)
    return bytes(buffer)


async def read_bounded_form(request: Request, *, max_files: int) -> FormData:
    """Parse a multipart form with bounded file and field counts.

    Args:
        request: Incoming request.
        max_files: Largest number of file parts.

    Returns:
        Parsed form.

    Raises:
        HTTPException: 422 when the form has too many files or fields, or is malformed.
    """
    try:
        return await request.form(max_files=max_files, max_fields=MAX_FORM_FIELDS)
    except HTTPException as exc:
        # Starlette answers 400 for too many parts; report it as a validation error.
        raise HTTPException(status_code=422, detail=f"Too many files or fields (at most {max_files} files).") from exc
    except Exception as exc:  # malformed multipart bodies
        raise HTTPException(status_code=422, detail="The upload form could not be read.") from exc


def uploaded_files(form: FormData) -> List[UploadFile]:
    """Return the file parts sent as ``files`` or ``file``.

    Args:
        form: Parsed multipart form.

    Returns:
        Uploaded files in request order.
    """
    files: List[UploadFile] = []
    for field_name in ("files", "file"):
        files.extend(
            value for value in form.getlist(field_name) if hasattr(value, "read") and hasattr(value, "filename")
        )
    return files


def validate_pdf_content(content: bytes, limits: ResourceLimits, *, label: str = "PDF") -> None:
    """Check that bytes are a parseable PDF within the page limits.

    Args:
        content: File content.
        limits: Resource limits (page count and page size).
        label: Name used in error messages.

    Raises:
        HTTPException: 422 for a non-PDF, a corrupt PDF, too many pages or an oversized page.
    """
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=422, detail=f"The {label} must be a valid PDF.")
    try:
        check_pdf_bytes(content, limits)
    except PdfLimitError as exc:
        raise HTTPException(status_code=422, detail=f"The {label} was rejected: {exc}") from exc


async def read_pdf_uploads(
    request: Request,
    *,
    max_files: int,
    max_file_bytes: int,
    max_total_bytes: int,
    limits: ResourceLimits,
) -> Tuple[FormData, List[Tuple[str, bytes]]]:
    """Read and validate several PDF uploads from one multipart request.

    Args:
        request: Incoming request.
        max_files: Largest number of PDFs.
        max_file_bytes: Largest single PDF.
        max_total_bytes: Largest sum of all PDFs.
        limits: Resource limits (page checks).

    Returns:
        The parsed form (for extra fields) and ``(filename, content)`` pairs.

    Raises:
        HTTPException: 413 or 422 as described in the module docstring.
    """
    reject_oversized_request(request, max_total_bytes + 1024 * 1024)
    form = await read_bounded_form(request, max_files=max_files)
    files = uploaded_files(form)
    if not files:
        raise HTTPException(status_code=422, detail="At least one PDF file is required.")
    if len(files) > max_files:
        raise HTTPException(status_code=422, detail=f"At most {max_files} PDF files can be uploaded at once.")
    uploads: List[Tuple[str, bytes]] = []
    total = 0
    for upload in files:
        if not (upload.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=422, detail="Uploaded files must all be PDFs.")
        content = await read_upload_limited(upload, max_file_bytes, label="PDF")
        total += len(content)
        if total > max_total_bytes:
            raise HTTPException(status_code=413, detail="The uploaded PDFs are too large in total.")
        validate_pdf_content(content, limits)
        uploads.append((upload.filename or "upload.pdf", content))
    return form, uploads


def validate_workbook_archive(content: bytes, filename: str, limits: ResourceLimits) -> None:
    """Reject workbook uploads that are not zip archives or would inflate too much.

    ``.xlsx`` and ``.xlsb`` are both zip containers. Checking the declared
    uncompressed size before parsing stops decompression bombs.

    Args:
        content: Uploaded workbook bytes.
        filename: Original file name (used only for the message).
        limits: Resource limits.

    Raises:
        HTTPException: 422 for a non-zip or corrupt file, 413 when the
            uncompressed content is larger than the limit.
    """
    if not content.startswith(ZIP_MAGIC):
        raise HTTPException(status_code=422, detail="The workbook is not a valid .xlsx or .xlsb file.")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            uncompressed = sum(entry.file_size for entry in archive.infolist())
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=422, detail="The workbook is not a valid .xlsx or .xlsb file.") from exc
    if uncompressed > limits.material_master_max_uncompressed_bytes:
        raise HTTPException(status_code=413, detail="The workbook content is too large once uncompressed.")
