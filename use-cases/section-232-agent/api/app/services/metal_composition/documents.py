"""Document upload validation for UI-driven classification flows."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Iterable, List, Optional

from app.models.metal_composition import DocumentReference
from .ui_state import StoredDocumentReference


class DocumentValidationError(ValueError):
    """Raised when a persisted document path is invalid."""


# Single client-facing message for every rejected document path. It names no
# path and does not say whether a file exists (findings #53, #64).
DOCUMENT_UNAVAILABLE_MESSAGE = (
    "One or more documents are not available for this item. Upload the PDF to this item and try again."
)


def _same_content(path: Path, content: bytes) -> bool:
    """Return whether the file at ``path`` holds exactly ``content``."""
    try:
        if path.stat().st_size != len(content):
            return False
        return path.read_bytes() == content
    except OSError:
        return False


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write ``content`` to ``path`` via a temporary file and ``os.replace``."""
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


class MetalCompositionDocumentStore:
    """Validate and store uploaded PDFs under the configured upload root."""

    def __init__(self, uploaded_root: Path) -> None:
        self.uploaded_root = uploaded_root.resolve()
        self.uploaded_root.mkdir(parents=True, exist_ok=True)

    def item_directory(self, *, dataset_scope: str, item_id: str) -> Path:
        """Return the upload folder of one item (``<root>/<scope>/<item_id>``).

        Raises ``DocumentValidationError`` when the scope or id would resolve
        outside the upload root.
        """
        directory = (self.uploaded_root / dataset_scope / item_id).resolve()
        if directory == self.uploaded_root or not directory.is_relative_to(self.uploaded_root):
            raise DocumentValidationError("Resolved upload target is outside the upload document root.")
        return directory

    def validate_paths(
        self,
        document_paths: Iterable[str],
        *,
        dataset_scope: Optional[str] = None,
        item_id: Optional[str] = None,
    ) -> List[DocumentReference]:
        """Validate PDF paths that a client wants to assign to an item.

        Inputs: the paths, and optionally the item they are assigned to.
        With ``dataset_scope`` and ``item_id`` every path must lie in that
        item's own upload folder, so a stale or forged request cannot attach
        another item's documents (finding #68).

        Paths are normally the ``relative_path`` values returned by the API
        (relative to the upload root). Absolute paths inside the upload root
        are still accepted for older clients.

        Containment is checked before the file system is touched, and every
        failure gives the same message without the path. A client therefore
        cannot probe which files exist on the server or learn its folder
        layout (findings #53, #64).

        Returns one ``DocumentReference`` per path. Raises
        ``DocumentValidationError`` for paths outside the allowed folder,
        non-PDF files and missing files.
        """
        allowed_root = self.uploaded_root
        if dataset_scope is not None and item_id is not None:
            allowed_root = self.item_directory(dataset_scope=dataset_scope, item_id=item_id)
        references: List[DocumentReference] = []
        for raw_path in document_paths:
            candidate = Path(str(raw_path or "").strip())
            if not str(candidate) or str(candidate) == ".":
                raise DocumentValidationError(DOCUMENT_UNAVAILABLE_MESSAGE)
            path = (candidate if candidate.is_absolute() else self.uploaded_root / candidate).resolve()
            if not path.is_relative_to(allowed_root):
                raise DocumentValidationError(DOCUMENT_UNAVAILABLE_MESSAGE)
            if path.suffix.lower() != ".pdf" or not path.is_file():
                raise DocumentValidationError(DOCUMENT_UNAVAILABLE_MESSAGE)
            references.append(self._build_reference(path, source="uploaded"))
        return references

    def references_from_paths(self, document_paths: Iterable[str], *, source: str) -> List[DocumentReference]:
        del source
        references: List[DocumentReference] = []
        for raw_path in document_paths:
            path = Path(raw_path).expanduser().resolve()
            if not path.exists() or not path.is_file():
                continue
            if not self._is_known_root(path):
                continue
            references.append(self._build_reference(path, source="uploaded"))
        return references

    def references_from_stored(self, document_refs: Iterable[StoredDocumentReference]) -> List[DocumentReference]:
        references: List[DocumentReference] = []
        for document_ref in document_refs:
            path = self.resolve_stored_path(document_ref)
            if path is None or not path.exists() or not path.is_file():
                continue
            references.append(self._build_reference(path, source=document_ref.source))
        return references

    def to_stored_reference(self, reference: DocumentReference) -> StoredDocumentReference:
        path = Path(reference.path).expanduser().resolve()
        if path.is_relative_to(self.uploaded_root):
            return StoredDocumentReference(source="uploaded", relative_path=reference.relative_path)
        raise DocumentValidationError(DOCUMENT_UNAVAILABLE_MESSAGE)

    def resolve_stored_path(self, document_ref: StoredDocumentReference) -> Optional[Path]:
        if document_ref.source != "uploaded":
            return None
        relative_path = Path(document_ref.relative_path)
        path = (self.uploaded_root / relative_path).resolve()
        if path.is_relative_to(self.uploaded_root):
            return path
        return None

    def save_uploaded_pdf(
        self,
        *,
        dataset_scope: str,
        item_id: str,
        filename: str,
        content: bytes,
    ) -> DocumentReference:
        """Store an uploaded PDF in the item's folder and return its reference.

        Inputs: the item key, the client file name and the PDF bytes.

        The file is written atomically: the bytes go to a temporary file in
        the same folder, are flushed to disk and then renamed into place, so
        a classification reading the folder never sees a half-written PDF.
        An existing file is never overwritten with different content, because
        earlier classifications cite it as evidence: when the name is taken
        by other bytes, the new file gets a content-hash suffix instead
        (finding #70). Uploading identical bytes again reuses the file.
        """
        sanitized_name = self._sanitize_filename(filename)
        target_dir = self.item_directory(dataset_scope=dataset_scope, item_id=item_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = (target_dir / sanitized_name).resolve()
        if not target_path.is_relative_to(target_dir):
            raise DocumentValidationError("Resolved upload target is outside the upload document root.")
        if target_path.exists() and not _same_content(target_path, content):
            digest = hashlib.sha256(content).hexdigest()[:12]
            target_path = target_path.with_name(f"{target_path.stem}-{digest}{target_path.suffix}")
        if not (target_path.exists() and _same_content(target_path, content)):
            _atomic_write_bytes(target_path, content)
        return self._build_reference(target_path, source="uploaded")

    def _is_known_root(self, path: Path) -> bool:
        return path.is_relative_to(self.uploaded_root)

    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        candidate = Path(filename or "").name.strip() or "uploaded.pdf"
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(candidate).stem).strip("._") or "uploaded"
        suffix = Path(candidate).suffix.lower()
        if suffix != ".pdf":
            suffix = ".pdf"
        return f"{stem}{suffix}"

    def _build_reference(self, path: Path, *, source: str) -> DocumentReference:
        if source != "uploaded":
            raise DocumentValidationError("Only uploaded PDFs can be assigned to items.")
        stat = path.stat()
        if path.is_relative_to(self.uploaded_root):
            relative_path = path.relative_to(self.uploaded_root).as_posix()
        else:
            raise DocumentValidationError(DOCUMENT_UNAVAILABLE_MESSAGE)
        return DocumentReference(
            path=str(path),
            relative_path=relative_path,
            file_name=path.name,
            source=source,
            size_bytes=int(stat.st_size),
        )
