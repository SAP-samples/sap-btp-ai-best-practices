"""Publish HTS catalog CSV sources to SAP HANA.

The HTS catalog lives in HANA twice:

* the managed *source files* (``HTS_2026_SOURCE_FILES``), one row per chapter
  CSV plus the code map; the Settings page lists them, and
* the compiled *catalog tables* (``HTS_2026_CATALOG`` and the code map
  table) that the tree search reads.

Every change rebuilds the compiled tables from the complete stored source set
plus the new files. That keeps both in sync: if only the compiled tables were
written (as ``refresh_hts_catalog_tables`` alone does), the next Settings
upload of a single chapter would rebuild the catalog from that one chapter.

Used by ``api/scripts/refresh_hts_hana_catalog.py``; it follows the same
steps as the Settings upload in ``section_232_service``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import pandas as pd

from app.errors import client_error_message

from .config import MetalCompositionSettings
from .hts_catalog import compile_hts_catalog_frame, compile_hts_code_map_frame, refresh_hts_catalog_tables
from .hts_catalog_sources import (
    CODE_MAP_FILENAME,
    decode_catalog_upload,
    normalize_hts_catalog_filename,
    validate_catalog_source_text,
)
from .store_protocols import HTSCatalogSourceStoreProtocol
from .timing import utc_now_iso

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HTSCatalogPublishResult:
    """Outcome of publishing a set of HTS catalog sources.

    Attributes:
        stored_file_count: Files written to the source-file table.
        overwritten_file_count: Of those, files that replaced a stored file.
        catalog_row_count: Rows in the compiled catalog table.
        code_map_row_count: Rows in the compiled code map table.
        catalog_frame: The compiled catalog, for refreshing in-memory resolvers.
        code_map_frame: The compiled code map, for the same purpose.
    """

    stored_file_count: int
    overwritten_file_count: int
    catalog_row_count: int
    code_map_row_count: int
    catalog_frame: pd.DataFrame
    code_map_frame: pd.DataFrame


def refresh_hts_catalog_from_source_texts(
    settings: MetalCompositionSettings,
    source_texts: Mapping[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Compile ``source_texts`` and replace the HANA catalog tables with them.

    Args:
        settings: Settings naming the HANA schema and catalog tables.
        source_texts: File name (``chapterNN.csv`` or ``hts_code_map.csv``)
            mapped to the CSV text; this is the complete source set.

    Returns:
        The compiled catalog frame, the compiled code map frame and the
        result of ``refresh_hts_catalog_tables``.
    """
    with TemporaryDirectory(prefix="managed-hts-catalog-") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        for filename, content_text in source_texts.items():
            (tmp_dir / filename).write_text(content_text, encoding="utf-8")
        catalog_frame = compile_hts_catalog_frame(csv_dir=tmp_dir)
        code_map_frame = compile_hts_code_map_frame(code_map_path=tmp_dir / CODE_MAP_FILENAME)
        refresh_result = refresh_hts_catalog_tables(
            settings=settings,
            csv_dir=tmp_dir,
            code_map_path=tmp_dir / CODE_MAP_FILENAME,
        )
    return catalog_frame, code_map_frame, refresh_result


def read_hts_catalog_directory(csv_dir: Path, code_map_path: Path | None = None) -> List[Tuple[str, str]]:
    """Read and validate the chapter CSVs of ``csv_dir`` (and the code map).

    Each file goes through the same decoding, file-name normalization and
    validation as a Settings upload.

    Args:
        csv_dir: Directory containing ``chapterNN.csv`` files.
        code_map_path: Optional code map CSV; defaults to
            ``csv_dir/hts_code_map.csv`` when that file exists.

    Returns:
        A list of ``(normalized_filename, text)`` pairs.

    Raises:
        ValueError: No chapter file found, or a file fails validation.
    """
    # Case-insensitive ``*.csv`` (Path.glob is case-sensitive on Linux/macOS).
    chapter_paths = sorted(
        path
        for path in csv_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".csv" and path.name.lower() != CODE_MAP_FILENAME
    )
    if not chapter_paths:
        raise ValueError(f"No chapter CSV files found in {csv_dir}.")
    paths = list(chapter_paths)
    resolved_code_map = code_map_path or (csv_dir / CODE_MAP_FILENAME)
    if resolved_code_map.is_file():
        paths.append(resolved_code_map)

    sources: List[Tuple[str, str]] = []
    for path in paths:
        raw_name = CODE_MAP_FILENAME if path == resolved_code_map else path.name
        text = decode_catalog_upload(raw_name, path.read_bytes())
        validate_catalog_source_text(raw_name, text)
        sources.append((normalize_hts_catalog_filename(raw_name, content_text=text), text))
    return sources


def publish_hts_catalog_sources(
    settings: MetalCompositionSettings,
    source_store: HTSCatalogSourceStoreProtocol,
    uploads: Sequence[Tuple[str, str]],
) -> HTSCatalogPublishResult:
    """Store ``uploads`` as HTS sources and rebuild the catalog tables.

    The catalog is compiled from the stored source set with ``uploads``
    applied on top, so files that are not part of ``uploads`` stay in the
    catalog. The source files are written only after the compiled tables
    were replaced successfully, and the refresh state shown on the Settings
    page records the outcome.

    Args:
        settings: Settings naming the HANA schema and tables.
        source_store: The HTS source-file store.
        uploads: Validated ``(normalized_filename, text)`` pairs.

    Returns:
        An ``HTSCatalogPublishResult``. Re-raises compile and HANA errors
        after recording a failed refresh state.
    """
    candidate_source_texts = dict(source_store.get_source_texts())
    candidate_source_texts.update({filename: text for filename, text in uploads})

    now = utc_now_iso()
    try:
        catalog_frame, code_map_frame, refresh_result = refresh_hts_catalog_from_source_texts(
            settings, candidate_source_texts
        )
        persisted_items, overwritten_count = source_store.upsert_sources(list(uploads))
    except Exception as exc:
        source_store.set_refresh_state(
            status="failed",
            last_refresh_at=now,
            last_refresh_error=client_error_message(exc, action="HTS catalog refresh", log=logger),
        )
        raise

    catalog_row_count = int(refresh_result.get("catalog_row_count") or len(catalog_frame))
    code_map_row_count = int(refresh_result.get("code_map_row_count") or len(code_map_frame))
    source_store.set_refresh_state(
        status="completed",
        last_refresh_at=now,
        last_refresh_error=None,
        catalog_row_count=catalog_row_count,
        code_map_row_count=code_map_row_count,
    )
    return HTSCatalogPublishResult(
        stored_file_count=len(persisted_items),
        overwritten_file_count=int(overwritten_count),
        catalog_row_count=catalog_row_count,
        code_map_row_count=code_map_row_count,
        catalog_frame=catalog_frame,
        code_map_frame=code_map_frame,
    )
