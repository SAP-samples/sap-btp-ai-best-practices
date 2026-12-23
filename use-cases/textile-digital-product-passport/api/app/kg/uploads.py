"""Secure temporary staging for multipart export bundles.

Uploaded files are transport artifacts only. The import pipeline reads them
through the existing export adapters, persists decoded evidence in HANA, and
removes the application-owned staging directory after a terminal job state.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal
from uuid import UUID

from fastapi import UploadFile

from app.kg.adapters import (
    ALTERNATIVE_EXPORT_FOLDER,
    PREFERRED_EXPORT_FOLDER,
    LABEL_SUPPLIER_FILENAME,
)

UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_UPLOAD_FILES = 100
UPLOAD_STAGING_BASE = Path(tempfile.gettempdir()) / "dpp-kg-imports"
QUALITY_UPLOAD_STAGING_BASE = Path(tempfile.gettempdir()) / "dpp-kg-quality"

UploadRole = Literal["contract", "preferred", "alternative"]

# Decompression-bomb limits for uploaded XLSX workbooks (finding #26). An XLSX
# file is a zip archive; the import parses its XML parts in memory. The sample
# bundle's largest workbook expands to 16 MB with a ratio of about 15.
MAX_WORKBOOK_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_WORKBOOK_ENTRIES = 10_000
MAX_WORKBOOK_ENTRY_RATIO = 100
# Entries below this size are not ratio-checked (tiny XML parts compress well).
WORKBOOK_RATIO_MIN_BYTES = 1024 * 1024


class UploadValidationError(ValueError):
    """Raised when multipart files violate the export-bundle contract."""


class UploadTooLargeError(UploadValidationError):
    """Raised when an upload exceeds the configured combined byte limit."""


@dataclass(frozen=True)
class StagedUpload:
    """Validated temporary export bundle ready for durable job creation.

    Attributes:
        import_id: UUID allocated before staging begins.
        source_root: Canonical bundle root consumed by ``ExportBundleAdapter``.
        manifest: File roles, names, sizes, and hashes retained as governance
            metadata after the temporary bytes are deleted.
    """

    import_id: str
    source_root: Path
    manifest: tuple[dict[str, Any], ...]


def staging_root(import_id: str, base: Path = UPLOAD_STAGING_BASE) -> Path:
    """Return the application-owned staging root for one UUID import ID.

    Args:
        import_id: Application-generated import UUID.
        base: Parent directory, overridden only by tests.

    Returns:
        Resolved child directory below the staging base.
    """

    normalized = str(UUID(import_id))
    return base.resolve() / normalized


def _validated_name(upload: UploadFile, role: UploadRole) -> str:
    """Return a safe source basename accepted for the supplied source role."""

    name = upload.filename or ""
    if not name or name != Path(name).name or "/" in name or "\\" in name:
        raise UploadValidationError("Uploaded filenames must be plain basenames")
    if name.startswith("~$"):
        raise UploadValidationError(f"Temporary Excel file is not allowed: {name}")
    if role == "contract":
        # Any name: the importer identifies the contract by its DPP_Data_Model sheet.
        if not name.lower().endswith(".xlsx"):
            raise UploadValidationError(f"Contract file must be XLSX: {name}")
        return name
    if role == "preferred":
        if LABEL_SUPPLIER_FILENAME.fullmatch(name) or name.lower().endswith(".xlsx"):
            return name
        raise UploadValidationError(
            f"Preferred file must be a TRPO4 CSV or XLSX export: {name}"
        )
    if not name.lower().endswith(".xlsx"):
        raise UploadValidationError(f"Alternative file must be XLSX: {name}")
    return name


def validate_workbook_archive(path: Path, name: str) -> None:
    """Reject XLSX files that are not zip archives or expand too much.

    Reads only the zip directory (sizes declared by each entry), never the
    content, so the check itself cannot be used for amplification.

    Args:
        path: Staged workbook file.
        name: Uploaded filename, used in the error message.

    Raises:
        UploadValidationError: The file is not a valid XLSX zip archive, has
            more than ``MAX_WORKBOOK_ENTRIES`` entries, expands beyond
            ``MAX_WORKBOOK_UNCOMPRESSED_BYTES``, or has an entry larger than
            ``WORKBOOK_RATIO_MIN_BYTES`` with a compression ratio above
            ``MAX_WORKBOOK_ENTRY_RATIO``.
    """

    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
    except (zipfile.BadZipFile, OSError) as error:
        raise UploadValidationError(f"Workbook is not a valid XLSX file: {name}") from error
    if len(entries) > MAX_WORKBOOK_ENTRIES:
        raise UploadValidationError(f"Workbook has too many parts: {name}")
    total = 0
    for entry in entries:
        total += entry.file_size
        if total > MAX_WORKBOOK_UNCOMPRESSED_BYTES:
            raise UploadValidationError(
                f"Workbook expands beyond {MAX_WORKBOOK_UNCOMPRESSED_BYTES} bytes: {name}"
            )
        if (
            entry.file_size > WORKBOOK_RATIO_MIN_BYTES
            and entry.file_size > MAX_WORKBOOK_ENTRY_RATIO * max(entry.compress_size, 1)
        ):
            raise UploadValidationError(f"Workbook has an implausible compression ratio: {name}")


def _destination(root: Path, role: UploadRole, name: str) -> Path:
    """Return the canonical adapter-compatible destination for one upload."""

    if role == "contract":
        return root / name
    folder = PREFERRED_EXPORT_FOLDER if role == "preferred" else ALTERNATIVE_EXPORT_FOLDER
    return root / folder / name


async def stage_export_bundle(
    import_id: str,
    contract_file: UploadFile,
    preferred_files: Iterable[UploadFile],
    alternative_files: Iterable[UploadFile],
    *,
    max_bytes: int,
    base: Path = UPLOAD_STAGING_BASE,
) -> StagedUpload:
    """Stream, validate, and stage one multipart export bundle.

    Args:
        import_id: Application-generated import UUID.
        contract_file: Canonical 96-field DPP workbook.
        preferred_files: label-supplier CSV and preferred S/4 workbook parts.
        alternative_files: Alternative S/4 workbook parts.
        max_bytes: Maximum combined bytes accepted for the request.
        base: Application staging parent, overridden only by tests.

    Returns:
        Staged bundle path and immutable file manifest.

    Raises:
        UploadValidationError: If names, roles, counts, or formats are invalid.
        UploadTooLargeError: If streamed bytes exceed ``max_bytes``.
    """

    preferred = list(preferred_files)
    alternative = list(alternative_files)
    uploads: list[tuple[UploadRole, UploadFile]] = [
        ("contract", contract_file),
        *(("preferred", item) for item in preferred),
        *(("alternative", item) for item in alternative),
    ]
    try:
        if len(uploads) > MAX_UPLOAD_FILES:
            raise UploadValidationError(
                f"At most {MAX_UPLOAD_FILES} files are allowed"
            )
        if not preferred or not alternative:
            raise UploadValidationError(
                "Preferred and alternative upload groups must not be empty"
            )
        names = [_validated_name(upload, role) for role, upload in uploads]
        if len(names) != len(set(names)):
            raise UploadValidationError("Duplicate uploaded filenames are not allowed")
        if not any(
            LABEL_SUPPLIER_FILENAME.fullmatch(item.filename or "") for item in preferred
        ):
            raise UploadValidationError("Preferred files require at least one TRPO4 CSV")
        if not any(
            (item.filename or "").lower().endswith(".xlsx") for item in preferred
        ):
            raise UploadValidationError(
                "Preferred files require at least one XLSX export"
            )

        root = staging_root(import_id, base)
        if root.exists():
            raise UploadValidationError(f"Upload staging already exists for {import_id}")
        manifest: list[dict[str, Any]] = []
        total_bytes = 0
        for (role, upload), name in zip(uploads, names, strict=True):
            destination = _destination(root, role, name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            file_bytes = 0
            with destination.open("xb") as stream:
                while chunk := await upload.read(UPLOAD_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    file_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise UploadTooLargeError(
                            f"Upload exceeds the {max_bytes}-byte limit"
                        )
                    digest.update(chunk)
                    stream.write(chunk)
            if name.lower().endswith(".xlsx"):
                validate_workbook_archive(destination, name)
            manifest.append(
                {
                    "role": role,
                    "filename": name,
                    "size_bytes": file_bytes,
                    "sha256": digest.hexdigest(),
                }
            )
    except Exception:
        cleanup_staged_upload(import_id, base=base)
        raise
    finally:
        for _, upload in uploads:
            await upload.close()
    return StagedUpload(import_id, root, tuple(manifest))


def cleanup_staged_upload(import_id: str, *, base: Path = UPLOAD_STAGING_BASE) -> None:
    """Delete one validated application-owned upload directory if it exists."""

    root = staging_root(import_id, base)
    if root.parent != base.resolve():
        raise ValueError("Refusing to clean a directory outside upload staging")
    if root.exists():
        shutil.rmtree(root)


@dataclass(frozen=True)
class StagedQualityPdf:
    """Validated temporary quality-report PDF ready for background ingestion.

    Attributes:
        job_id: UUID allocated before staging begins (shared with the job row).
        pdf_path: Absolute path of the staged PDF the background task reads.
        filename: Validated original basename.
        sha256: SHA-256 of the staged bytes.
        size_bytes: Number of bytes written.
        mime_type: Reported content type, defaulting to ``application/pdf``.
    """

    job_id: str
    pdf_path: Path
    filename: str
    sha256: str
    size_bytes: int
    mime_type: str


def _validated_pdf_name(upload: UploadFile) -> str:
    """Return a safe ``.pdf`` basename for a quality-report upload.

    Args:
        upload: The multipart file.

    Returns:
        The validated basename.

    Raises:
        UploadValidationError: If the name is not a plain ``.pdf`` basename.
    """

    name = upload.filename or ""
    if not name or name != Path(name).name or "/" in name or "\\" in name:
        raise UploadValidationError("Uploaded filename must be a plain basename")
    if not name.lower().endswith(".pdf"):
        raise UploadValidationError(f"Quality report must be a PDF: {name}")
    return name


async def stage_quality_pdf(
    job_id: str,
    upload: UploadFile,
    *,
    max_bytes: int,
    base: Path = QUALITY_UPLOAD_STAGING_BASE,
) -> StagedQualityPdf:
    """Stream, validate, and stage one quality-report PDF.

    Args:
        job_id: Application-generated job UUID.
        upload: The multipart PDF file.
        max_bytes: Maximum accepted byte size.
        base: Application staging parent, overridden only by tests.

    Returns:
        The staged PDF descriptor (path, hash, size, mime type).

    Raises:
        UploadValidationError: If the filename or format is invalid.
        UploadTooLargeError: If streamed bytes exceed ``max_bytes``.
    """

    try:
        name = _validated_pdf_name(upload)
        root = staging_root(job_id, base)
        if root.exists():
            raise UploadValidationError(f"Upload staging already exists for {job_id}")
        root.mkdir(parents=True)
        destination = root / name
        digest = hashlib.sha256()
        file_bytes = 0
        with destination.open("xb") as stream:
            while chunk := await upload.read(UPLOAD_CHUNK_BYTES):
                file_bytes += len(chunk)
                if file_bytes > max_bytes:
                    raise UploadTooLargeError(
                        f"Upload exceeds the {max_bytes}-byte limit"
                    )
                digest.update(chunk)
                stream.write(chunk)
    except Exception:
        cleanup_staged_quality_upload(job_id, base=base)
        raise
    finally:
        await upload.close()
    return StagedQualityPdf(
        job_id=job_id,
        pdf_path=destination,
        filename=name,
        sha256=digest.hexdigest(),
        size_bytes=file_bytes,
        mime_type=upload.content_type or "application/pdf",
    )


def cleanup_staged_quality_upload(
    job_id: str, *, base: Path = QUALITY_UPLOAD_STAGING_BASE
) -> None:
    """Delete one validated application-owned quality-PDF staging dir if present."""

    root = staging_root(job_id, base)
    if root.parent != base.resolve():
        raise ValueError("Refusing to clean a directory outside quality staging")
    if root.exists():
        shutil.rmtree(root)
