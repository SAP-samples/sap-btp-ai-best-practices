"""Serving-store abstractions for PDF-grounded metal composition inference."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.models.metal_composition import MetalCompositionCandidate
from app.utils.hana import HANAConnection

from .config import MetalCompositionSettings, get_settings
from .limits import get_resource_limits
from .timing import finish_timing, utc_now_iso
from .workbook_format import pandas_engine_for_material_master_workbook

logger = logging.getLogger(__name__)

PRODUCT_CODE_COLUMN = "Product code"
PN_COLUMN = "PN Revised/ Standardized"
PART_DESCRIPTION_COLUMN = "Part description"
NEW_PART_DESCRIPTION_COLUMN = "New Part Description"
SITE_COLUMN = "Site"
BUSINESS_SEGMENT_COLUMN = "Business Segment"
PRIORITY_COLUMN = "Priority"
PRIORITY_DETAIL_COLUMN = "Priority.1"
MATERIAL_CONTENT_METHOD_COLUMN = "Material Content Method"
MATERIAL_IDENTIFIED_COLUMN = "MaterialIdentified"
TOTAL_WEIGHT_COLUMN = "Total Weight (Gram)"
DATE_STARTED_COLUMN = "Date Started"
DATE_COMPLETED_COLUMN = "Date Completed"
STATUS_COLUMN = "Material Content Status"
SAFE_SOURCE_COLUMNS = [
    PRIORITY_COLUMN,
    BUSINESS_SEGMENT_COLUMN,
    SITE_COLUMN,
    PRODUCT_CODE_COLUMN,
    PN_COLUMN,
    PART_DESCRIPTION_COLUMN,
    NEW_PART_DESCRIPTION_COLUMN,
    PRIORITY_DETAIL_COLUMN,
    MATERIAL_CONTENT_METHOD_COLUMN,
    MATERIAL_IDENTIFIED_COLUMN,
    TOTAL_WEIGHT_COLUMN,
    DATE_STARTED_COLUMN,
    DATE_COMPLETED_COLUMN,
]
SNAPSHOT_SOURCE_FILENAME = "source_lookup.parquet"
SNAPSHOT_PREPARED_FILENAME = "prepared_features.parquet"
SNAPSHOT_METADATA_FILENAME = "metadata.json"
# Pickle files of earlier versions. They are never read, only deleted.
LEGACY_SNAPSHOT_SOURCE_PICKLE_FILENAME = "source_lookup.pkl"
LEGACY_SNAPSHOT_PREPARED_PICKLE_FILENAME = "prepared_features.pkl"
SNAPSHOT_GENERATIONS_DIRNAME = "snapshots"
SNAPSHOT_POINTER_FILENAME = "snapshot_current.json"
# Generation names: UTC timestamp plus a random suffix, e.g.
# "20261223T101500123456Z-1a2b3c4d". They sort in creation order.
_SNAPSHOT_GENERATION_PATTERN = re.compile(r"\d{8}T\d{12}Z-[0-9a-f]{8}")
SOURCE_PREFIX = "source__"
PREPARED_PREFIX = "prepared__"
TOP_LEVEL_MATERIAL_MASTER_GRAM_COLUMNS = {
    "steel": "Steel_grams",
    "aluminum": "Aluminum_grams",
    "copper": "Copper_grams",
    "cast_iron": "Cast_Iron_grams",
}
TOP_LEVEL_MATERIAL_MASTER_WORKBOOK_GRAM_COLUMNS = {
    "Aluminum_grams": "Aluminum  - Gram",
    "Copper_grams": "Copper - Gram",
    "Cast_Iron_grams": "Cast Iron - Gram",
}
STEEL_SUBTYPE_MATERIAL_MASTER_GRAM_COLUMNS = {
    "electrical_steel": "Electrical_Steel_grams",
    "cold_rolled_coil_steel": "Cold_Rolled_Coil_Steel_grams",
    "hot_rolled_coil_steel": "Hot_Rolled_Coil_Steel_grams",
    "stainless_steel_304": "Stainless_Steel_304_grams",
    "stainless_steel_316": "Stainless_Steel_316_grams",
    "stainless_steel_bar": "Stainless_Steel_Bar_grams",
    "duplex_steel": "Duplex_Steel_grams",
    "cast_steel": "Cast_Steel_grams",
}
STEEL_SUBTYPE_MATERIAL_MASTER_WORKBOOK_GRAM_COLUMNS = {
    "Electrical_Steel_grams": "Electrical Steel - Grams",
    "Cold_Rolled_Coil_Steel_grams": "Cold-Rolled Coil Steel -Grams",
    "Hot_Rolled_Coil_Steel_grams": "Hot-Rolled Coil Steel - Grams",
    "Stainless_Steel_304_grams": "Stainless Steel 304 - Grams",
    "Stainless_Steel_316_grams": "Stainless Steel 316 - Grams",
    "Stainless_Steel_Bar_grams": "Stainless Steel Bar - Grams",
    "Duplex_Steel_grams": "Duplex Steel - Grams",
    "Cast_Steel_grams": "Cast Steel - Gram",
}


def _new_snapshot_generation() -> str:
    """Return a new, sortable snapshot generation name (UTC time + random)."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so readers see the old or the new content.

    The text goes to a temporary file in the same directory, is flushed to
    disk and then moved over ``path`` with ``os.replace``.
    """
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _clean_text_value(value: object) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _parse_numeric_scalar(value: object) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    try:
        if isinstance(value, str):
            value = value.strip().replace(",", ".")
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_numeric_series(series: pd.Series) -> pd.Series:
    if series.empty:
        return series.astype(float)
    cleaned = series.map(
        lambda value: value.strip().replace(",", ".") if isinstance(value, str) else value
    )
    return pd.to_numeric(cleaned, errors="coerce")


def normalize_lookup_value(value: object) -> str:
    text = _clean_text_value(value)
    return text.lower() if text else ""


def _timestamp_to_iso(value: object) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    ts = pd.Timestamp(value)
    return ts.date().isoformat()


def _parse_lookup_dates(series: pd.Series) -> pd.Series:
    cleaned = series.map(_clean_text_value)
    numeric = _parse_numeric_series(series)
    excel = pd.to_datetime(numeric, unit="D", origin="1899-12-30", errors="coerce")
    direct = pd.to_datetime(cleaned.where(numeric.isna()), errors="coerce", dayfirst=True)
    return direct.where(direct.notna(), excel)


def _filter_complete_rows(raw_df: pd.DataFrame) -> pd.DataFrame:
    if STATUS_COLUMN not in raw_df.columns:
        return raw_df.copy()
    status = raw_df[STATUS_COLUMN].map(lambda value: (_clean_text_value(value) or "").lower())
    return raw_df.loc[status == "complete"].copy()


def _build_source_frame_from_complete_df(complete_df: pd.DataFrame) -> pd.DataFrame:
    source = pd.DataFrame(index=complete_df.index)
    source["source_row_id"] = complete_df.index.astype(int)
    source["normalized_product_code"] = complete_df[PRODUCT_CODE_COLUMN].map(normalize_lookup_value)

    parsed_started = _parse_lookup_dates(
        complete_df.get(DATE_STARTED_COLUMN, pd.Series(index=complete_df.index, dtype=object))
    )
    parsed_completed = _parse_lookup_dates(
        complete_df.get(DATE_COMPLETED_COLUMN, pd.Series(index=complete_df.index, dtype=object))
    )
    parsed_weight = _parse_numeric_series(
        complete_df.get(TOTAL_WEIGHT_COLUMN, pd.Series(index=complete_df.index, dtype=object))
    )

    for column in SAFE_SOURCE_COLUMNS:
        if column == DATE_STARTED_COLUMN:
            source[column] = parsed_started.map(_timestamp_to_iso)
        elif column == DATE_COMPLETED_COLUMN:
            source[column] = parsed_completed.map(_timestamp_to_iso)
        elif column == TOTAL_WEIGHT_COLUMN:
            source[column] = parsed_weight.astype(float)
        else:
            raw_series = complete_df.get(column, pd.Series(index=complete_df.index, dtype=object))
            source[column] = raw_series.map(_clean_text_value)

    return source.reset_index(drop=True)


def _default_prepared_df(source_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"source_row_id": source_df["source_row_id"].astype(int)})


def _parse_numeric_series_or_default(complete_df: pd.DataFrame, column: str) -> pd.Series:
    if column not in complete_df.columns:
        return pd.Series(0.0, index=complete_df.index, dtype=float)
    return _parse_numeric_series(complete_df[column]).fillna(0.0).astype(float)


def _build_prepared_frame_from_complete_df(complete_df: pd.DataFrame) -> pd.DataFrame:
    prepared = pd.DataFrame(index=complete_df.index)
    prepared["source_row_id"] = complete_df.index.astype(int)

    steel_total = pd.Series(0.0, index=complete_df.index, dtype=float)
    steel_subtype_values: Dict[str, pd.Series] = {}
    for prepared_column, workbook_column in STEEL_SUBTYPE_MATERIAL_MASTER_WORKBOOK_GRAM_COLUMNS.items():
        grams = _parse_numeric_series_or_default(complete_df, workbook_column)
        steel_subtype_values[prepared_column] = grams
        steel_total = steel_total.add(grams, fill_value=0.0)

    prepared["Steel_grams"] = steel_total.astype(float)
    for prepared_column, workbook_column in TOP_LEVEL_MATERIAL_MASTER_WORKBOOK_GRAM_COLUMNS.items():
        prepared[prepared_column] = _parse_numeric_series_or_default(complete_df, workbook_column)
    for prepared_column, grams in steel_subtype_values.items():
        prepared[prepared_column] = grams.astype(float)

    return prepared.reset_index(drop=True)


def build_serving_frames_from_raw_df(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    complete_df = _filter_complete_rows(raw_df)
    if complete_df.empty:
        raise ValueError("No completed Material Master rows found in workbook")
    source_df = _build_source_frame_from_complete_df(complete_df)
    prepared_df = _build_prepared_frame_from_complete_df(complete_df)
    return source_df, prepared_df


def _coerce_prepared_types(prepared_df: pd.DataFrame) -> pd.DataFrame:
    frame = prepared_df.reset_index(drop=True).copy()
    if "source_row_id" not in frame.columns:
        return pd.DataFrame(columns=["source_row_id"])
    frame["source_row_id"] = pd.to_numeric(frame["source_row_id"], errors="raise").astype(int)
    if "row_id" in frame.columns:
        frame["row_id"] = pd.to_numeric(frame["row_id"], errors="coerce").fillna(-1).astype(int)
    return frame


def build_serving_table_frame(source_df: pd.DataFrame, prepared_df: pd.DataFrame) -> pd.DataFrame:
    source_indexed = source_df.set_index("source_row_id", drop=False).sort_index()
    prepared_indexed = _coerce_prepared_types(prepared_df).set_index("source_row_id", drop=False).sort_index()
    merged = pd.DataFrame(index=source_indexed.index)
    merged["source_row_id"] = source_indexed["source_row_id"].astype(int)
    merged["normalized_product_code"] = source_indexed["normalized_product_code"]

    for column in source_indexed.columns:
        if column in {"source_row_id", "normalized_product_code"}:
            continue
        merged[f"{SOURCE_PREFIX}{column}"] = source_indexed[column]

    for column in prepared_indexed.columns:
        if column == "source_row_id":
            continue
        merged[f"{PREPARED_PREFIX}{column}"] = prepared_indexed[column]

    return merged.reset_index(drop=True)


def split_serving_table_frame(serving_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    source_columns = [
        "source_row_id",
        "normalized_product_code",
        *[column for column in serving_df.columns if column.startswith(SOURCE_PREFIX)],
    ]
    prepared_columns = [
        "source_row_id",
        *[column for column in serving_df.columns if column.startswith(PREPARED_PREFIX)],
    ]

    source_df = serving_df[source_columns].copy()
    source_df.columns = [
        column.replace(SOURCE_PREFIX, "", 1) if column.startswith(SOURCE_PREFIX) else column
        for column in source_df.columns
    ]
    source_df["source_row_id"] = pd.to_numeric(source_df["source_row_id"], errors="raise").astype(int)
    if TOTAL_WEIGHT_COLUMN in source_df.columns:
        source_df[TOTAL_WEIGHT_COLUMN] = pd.to_numeric(source_df[TOTAL_WEIGHT_COLUMN], errors="coerce")

    prepared_df = serving_df[prepared_columns].copy()
    prepared_df.columns = [
        column.replace(PREPARED_PREFIX, "", 1) if column.startswith(PREPARED_PREFIX) else column
        for column in prepared_df.columns
    ]
    prepared_df = _coerce_prepared_types(prepared_df)
    return source_df.reset_index(drop=True), prepared_df.reset_index(drop=True)


@dataclass(frozen=True)
class ResolvedMaterialRecord:
    product_code: str
    source_row_id: int
    source_row: Dict[str, Any]
    summary: MetalCompositionCandidate


@dataclass(frozen=True)
class MaterialMasterMetalProfile:
    source_row_id: int
    top_level_grams: Dict[str, float]
    steel_subtype_grams: Dict[str, float]


class ServingStore:
    """In-memory serving store used on the request path."""

    def __init__(
        self,
        source_df: pd.DataFrame,
        prepared_df: pd.DataFrame,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._source_df = source_df.reset_index(drop=True).copy()
        self._prepared_df = _coerce_prepared_types(prepared_df)
        self._metadata = dict(metadata or {})
        self._source_by_row_id = self._source_df.set_index("source_row_id", drop=False).sort_index()
        self._prepared_by_row_id = self._prepared_df.set_index("source_row_id", drop=False).sort_index()
        grouped = (
            self._source_df.groupby("normalized_product_code", sort=False)["source_row_id"]
            .apply(list)
            .to_dict()
        )
        self._lookup_by_product_code = {
            key: [int(value) for value in values]
            for key, values in grouped.items()
            if key
        }

    @property
    def source_df(self) -> pd.DataFrame:
        return self._source_df

    @property
    def prepared_df(self) -> pd.DataFrame:
        return self._prepared_df

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._metadata)

    def get_material_master_metal_profile(self, source_row_id: int) -> MaterialMasterMetalProfile:
        if int(source_row_id) not in self._prepared_by_row_id.index:
            raise KeyError(f"prepared Material Master profile for source_row_id {source_row_id} not found")
        row = self._prepared_by_row_id.loc[int(source_row_id)]
        return MaterialMasterMetalProfile(
            source_row_id=int(source_row_id),
            top_level_grams={
                metal: float(_parse_numeric_scalar(row.get(column)) or 0.0)
                for metal, column in TOP_LEVEL_MATERIAL_MASTER_GRAM_COLUMNS.items()
            },
            steel_subtype_grams={
                subtype: float(_parse_numeric_scalar(row.get(column)) or 0.0)
                for subtype, column in STEEL_SUBTYPE_MATERIAL_MASTER_GRAM_COLUMNS.items()
            },
        )

    def lookup_candidates(self, product_code: str) -> List[MetalCompositionCandidate]:
        normalized = normalize_lookup_value(product_code)
        row_ids = self._lookup_by_product_code.get(normalized, [])
        return [self._build_candidate(int(row_id)) for row_id in row_ids]

    def get_resolved_record(
        self,
        *,
        product_code: str,
        source_row_id: int,
    ) -> ResolvedMaterialRecord:
        if int(source_row_id) not in self._source_by_row_id.index:
            raise KeyError(f"source_row_id {source_row_id} not found")
        return ResolvedMaterialRecord(
            product_code=_clean_text_value(product_code) or product_code,
            source_row_id=int(source_row_id),
            source_row=self._build_safe_source_context(int(source_row_id)),
            summary=self._build_candidate(int(source_row_id)),
        )

    def resolve(
        self,
        product_code: str,
        selected_source_row_id: Optional[int] = None,
    ) -> Tuple[Optional[ResolvedMaterialRecord], List[MetalCompositionCandidate]]:
        candidates = self.lookup_candidates(product_code)
        if not candidates:
            return None, []
        if len(candidates) == 1:
            row_id = candidates[0].source_row_id
            return self.get_resolved_record(product_code=product_code, source_row_id=row_id), candidates
        if selected_source_row_id is None:
            return None, candidates
        if all(candidate.source_row_id != int(selected_source_row_id) for candidate in candidates):
            return None, candidates
        return (
            self.get_resolved_record(
                product_code=product_code,
                source_row_id=int(selected_source_row_id),
            ),
            candidates,
        )

    def _build_candidate(self, source_row_id: int) -> MetalCompositionCandidate:
        row = self._source_by_row_id.loc[int(source_row_id)]
        return MetalCompositionCandidate(
            source_row_id=int(source_row_id),
            source_kind="mm",
            pn_revised_standardized=_clean_text_value(row.get(PN_COLUMN)),
            part_description=_clean_text_value(row.get(PART_DESCRIPTION_COLUMN)),
            new_part_description=_clean_text_value(row.get(NEW_PART_DESCRIPTION_COLUMN)),
            priority_detail=_clean_text_value(row.get(PRIORITY_DETAIL_COLUMN)),
            site=_clean_text_value(row.get(SITE_COLUMN)),
            business_segment=_clean_text_value(row.get(BUSINESS_SEGMENT_COLUMN)),
            total_weight_gram=_parse_numeric_scalar(row.get(TOTAL_WEIGHT_COLUMN)),
            date_started=_clean_text_value(row.get(DATE_STARTED_COLUMN)),
            date_completed=_clean_text_value(row.get(DATE_COMPLETED_COLUMN)),
        )

    def _build_safe_source_context(self, source_row_id: int) -> Dict[str, Any]:
        row = self._source_by_row_id.loc[int(source_row_id)]
        safe_context: Dict[str, Any] = {}
        for column in SAFE_SOURCE_COLUMNS:
            if column not in row.index:
                continue
            value = row.get(column)
            if column == TOTAL_WEIGHT_COLUMN:
                safe_context[column] = _parse_numeric_scalar(value)
            else:
                safe_context[column] = _clean_text_value(value)
        return safe_context

class WorkbookStore(ServingStore):
    """Build a serving store directly from the workbook."""

    @classmethod
    def from_settings(cls, settings: MetalCompositionSettings) -> "WorkbookStore":
        """Build a workbook-backed serving store from the configured Material Master file.

        Args:
            settings: Metal composition settings containing the workbook path
                and sheet name to load.

        Returns:
            A workbook-backed serving store built from the configured sheet.
        """

        max_rows = get_resource_limits().material_master_max_rows
        raw_df = pd.read_excel(
            settings.workbook_path,
            sheet_name=settings.sheet_name,
            engine=pandas_engine_for_material_master_workbook(settings.workbook_path),
            # Read at most one row more than allowed, so an oversized sheet is
            # detected without parsing it completely.
            nrows=max_rows + 1,
        )
        if len(raw_df) > max_rows:
            raise ValueError(f"The Material Master sheet has more than {max_rows} rows.")
        source_df, prepared_df = build_serving_frames_from_raw_df(raw_df)
        metadata = {
            "source": "workbook",
            "workbook_path": str(settings.workbook_path),
            "sheet_name": settings.sheet_name,
            "row_count": int(len(source_df)),
        }
        return cls(source_df=source_df, prepared_df=prepared_df, metadata=metadata)


class LocalSnapshotStore:
    """Persist or load the serving store from local Parquet snapshots.

    Each save writes a complete *generation* (source frame, prepared frame and
    metadata) into its own directory under ``<cache_dir>/snapshots/`` and then
    switches the ``snapshot_current.json`` pointer with an atomic
    ``os.replace``. A reader therefore sees either the previous or the new
    generation, never a mix of files from two saves, and a crash mid-save
    leaves the previous generation in place.

    Only Parquet and JSON are read: pickle snapshots were removed because
    unpickling a file that someone could replace in the cache directory runs
    arbitrary code.
    """

    def __init__(self, settings: MetalCompositionSettings) -> None:
        """Bind the store to ``settings.cache_dir``; nothing is read yet."""
        self.settings = settings
        self.cache_dir = settings.cache_dir
        self.generations_dir = self.cache_dir / SNAPSHOT_GENERATIONS_DIRNAME
        self.pointer_path = self.cache_dir / SNAPSHOT_POINTER_FILENAME
        # Flat files written by earlier versions directly in the cache
        # directory. They are still read when no pointer exists yet.
        self.legacy_source_path = self.cache_dir / SNAPSHOT_SOURCE_FILENAME
        self.legacy_prepared_path = self.cache_dir / SNAPSHOT_PREPARED_FILENAME
        self.legacy_metadata_path = self.cache_dir / SNAPSHOT_METADATA_FILENAME

    def _current_generation_dir(self) -> Optional[Path]:
        """Return the directory of the generation the pointer names, if any.

        Returns ``None`` when there is no pointer. Raises ``FileNotFoundError``
        when the pointer is unreadable or names a missing or unsafe directory.
        """
        if not self.pointer_path.exists():
            return None
        try:
            pointer = json.loads(self.pointer_path.read_text(encoding="utf-8"))
            generation = str(pointer["generation"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise FileNotFoundError("The snapshot pointer is unreadable") from exc
        if not _SNAPSHOT_GENERATION_PATTERN.fullmatch(generation):
            raise FileNotFoundError("The snapshot pointer names an invalid generation")
        generation_dir = self.generations_dir / generation
        if not generation_dir.is_dir():
            raise FileNotFoundError("The current snapshot generation is missing")
        return generation_dir

    def load(self) -> ServingStore:
        """Load the current snapshot generation.

        Falls back to the flat Parquet files of earlier versions when no
        generation was written yet. Returns a ``ServingStore`` whose metadata
        has ``source="local_snapshot"``. Raises ``FileNotFoundError`` when no
        usable snapshot exists.
        """
        generation_dir = self._current_generation_dir()
        if generation_dir is not None:
            source_path = generation_dir / SNAPSHOT_SOURCE_FILENAME
            prepared_path = generation_dir / SNAPSHOT_PREPARED_FILENAME
            metadata_path = generation_dir / SNAPSHOT_METADATA_FILENAME
        else:
            source_path = self.legacy_source_path
            prepared_path = self.legacy_prepared_path
            metadata_path = self.legacy_metadata_path

        if not source_path.exists():
            raise FileNotFoundError("Metal composition snapshot files are missing")

        source_df = pd.read_parquet(source_path)
        if prepared_path.exists():
            prepared_df = pd.read_parquet(prepared_path)
        else:
            prepared_df = _default_prepared_df(source_df)

        metadata: Dict[str, Any] = {}
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["source"] = "local_snapshot"
        metadata["snapshot_format"] = "parquet"
        return ServingStore(source_df=source_df, prepared_df=prepared_df, metadata=metadata)

    def save(self, store: ServingStore, *, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Write ``store`` as a new generation and make it the current one.

        Inputs are the serving store and optional extra metadata. The files go
        to a temporary directory first, which is renamed into place, and only
        then is the pointer replaced. Older generations are pruned afterwards.
        Raises the Parquet engine's error when Parquet cannot be written; the
        caller treats a failed save as "snapshot not saved".
        """
        self.generations_dir.mkdir(parents=True, exist_ok=True)
        generation = _new_snapshot_generation()
        staging_dir = self.generations_dir / f".staging-{generation}"
        final_dir = self.generations_dir / generation
        staging_dir.mkdir()
        try:
            store.source_df.to_parquet(staging_dir / SNAPSHOT_SOURCE_FILENAME, index=False)
            store.prepared_df.to_parquet(staging_dir / SNAPSHOT_PREPARED_FILENAME, index=False)
            snapshot_metadata = {
                **store.metadata,
                **dict(metadata or {}),
                "snapshot_format": "parquet",
                "snapshot_generation": generation,
                "saved_at": utc_now_iso(),
            }
            (staging_dir / SNAPSHOT_METADATA_FILENAME).write_text(
                json.dumps(snapshot_metadata, indent=2), encoding="utf-8"
            )
            os.replace(staging_dir, final_dir)
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        _atomic_write_text(self.pointer_path, json.dumps({"generation": generation}))
        self._prune_generations(current=generation)
        self._remove_legacy_files()

    def _prune_generations(self, *, current: str) -> None:
        """Delete generations older than the previous one.

        The current generation, the one before it (a reader may still be
        loading it) and any newer generation (a concurrent save in another
        worker) are kept. Abandoned staging directories are removed too.
        Failures are logged and ignored: pruning only frees disk space.
        """
        try:
            entries = sorted(entry for entry in self.generations_dir.iterdir() if entry.is_dir())
        except OSError:
            return
        finished = [entry.name for entry in entries if not entry.name.startswith(".")]
        older = [name for name in finished if name < current]
        keep = {current, *older[-1:]}
        for entry in entries:
            name = entry.name
            if name.startswith(".staging-"):
                stale = name.removeprefix(".staging-") < current
            else:
                stale = name < current and name not in keep
            if stale:
                shutil.rmtree(entry, ignore_errors=True)

    def _remove_legacy_files(self) -> None:
        """Delete flat snapshot files of earlier versions, including pickles."""
        for path in (
            self.legacy_source_path,
            self.legacy_prepared_path,
            self.legacy_metadata_path,
            self.cache_dir / LEGACY_SNAPSHOT_SOURCE_PICKLE_FILENAME,
            self.cache_dir / LEGACY_SNAPSHOT_PREPARED_PICKLE_FILENAME,
        ):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove the legacy snapshot file %s", path.name)


class ServingTableNotLoadedError(RuntimeError):
    """The HANA serving table does not exist yet or has no rows.

    HANA itself works (login and catalog lookup succeeded); the workspace is
    simply empty, for example on a new HANA instance before the first
    Material Master upload. ``load_serving_store`` answers this with an empty
    store instead of stopping the API, so the Settings page can be used to
    load the data.
    """


def build_empty_serving_store(*, metadata: Optional[Dict[str, Any]] = None) -> ServingStore:
    """Return a serving store with no rows but the usual columns.

    Used when the HANA serving table is missing or empty. The source frame
    carries the lookup columns and every column of ``SAFE_SOURCE_COLUMNS``,
    so filters and listings that read them work and simply return nothing.

    Inputs: optional metadata for the store. Returns a ``ServingStore`` with
    zero rows.
    """
    source_df = pd.DataFrame(
        columns=["source_row_id", "normalized_product_code", *SAFE_SOURCE_COLUMNS]
    )
    source_df["source_row_id"] = source_df["source_row_id"].astype(int)
    prepared_df = pd.DataFrame(columns=["source_row_id"])
    return ServingStore(source_df=source_df, prepared_df=prepared_df, metadata=metadata)


class HanaServingStore:
    """Load or refresh the denormalized serving table from SAP HANA."""

    def __init__(self, settings: MetalCompositionSettings) -> None:
        self.settings = settings
        self.connection = HANAConnection()

    def load(self) -> ServingStore:
        """Read the serving table into a ``ServingStore``.

        Raises ``ServingTableNotLoadedError`` when the table does not exist or
        has no rows. Login, binding and permission errors propagate unchanged,
        because ``catalog_has_table`` does not hide them.
        """
        try:
            schema = self.settings.hana_schema or None
            if not self.connection.catalog_has_table(self.settings.hana_table, schema=schema):
                raise ServingTableNotLoadedError(
                    f"HANA serving table {self.settings.hana_table} does not exist in schema "
                    f"{schema or 'CURRENT_SCHEMA'}."
                )
            frame = self.connection.fetch_dataframe(
                self.settings.hana_table,
                schema=schema,
            )
            if frame.empty:
                raise ServingTableNotLoadedError(
                    f"HANA serving table {self.settings.hana_table} has no rows."
                )
            source_df, prepared_df = split_serving_table_frame(frame)
            metadata = {
                "source": "hana",
                "hana_schema": self.settings.hana_schema,
                "hana_table": self.settings.hana_table,
                "row_count": int(len(source_df)),
            }
            return ServingStore(source_df=source_df, prepared_df=prepared_df, metadata=metadata)
        finally:
            self.connection.disconnect()

    def refresh_from_store(self, store: ServingStore) -> Dict[str, Any]:
        try:
            serving_df = build_serving_table_frame(store.source_df, store.prepared_df)
            return self.connection.refresh_serving_table(
                frame=serving_df,
                table=self.settings.hana_table,
                schema=self.settings.hana_schema or None,
                primary_key="source_row_id",
                index_columns=["normalized_product_code"],
            )
        finally:
            self.connection.disconnect()


@dataclass(frozen=True)
class ServingStoreLoadResult:
    store: ServingStore
    startup_timing: Dict[str, Any]
    loaded_from: str


def _load_from_hana(settings: MetalCompositionSettings) -> ServingStore:
    return HanaServingStore(settings).load()


def _load_from_snapshot(settings: MetalCompositionSettings) -> ServingStore:
    return LocalSnapshotStore(settings).load()


def load_serving_store(settings: Optional[MetalCompositionSettings] = None) -> ServingStoreLoadResult:
    config = settings or get_settings()
    started_perf = perf_counter()
    started_at = utc_now_iso()
    substeps: Dict[str, Any] = {}
    snapshot = LocalSnapshotStore(config)

    if config.data_source == "workbook":
        logger.warning(
            "Loading metal composition serving data from workbook compatibility mode at %s. "
            "HANA remains the preferred runtime source.",
            config.workbook_path,
        )
        workbook_started_perf = perf_counter()
        workbook_started_at = utc_now_iso()
        store = WorkbookStore.from_settings(config)
        substeps["load_workbook"] = finish_timing(
            workbook_started_perf,
            workbook_started_at,
            details={"workbook_path": str(config.workbook_path)},
        )
        startup_timing = finish_timing(
            started_perf,
            started_at,
            details={"cache_source": "workbook"},
            substeps=substeps,
        )
        return ServingStoreLoadResult(store=store, startup_timing=startup_timing, loaded_from="workbook")

    if config.data_source == "snapshot":
        logger.warning(
            "Loading metal composition serving data from local snapshot compatibility mode in %s. "
            "HANA remains the preferred runtime source.",
            config.cache_dir,
        )
        snapshot_started_perf = perf_counter()
        snapshot_started_at = utc_now_iso()
        store = snapshot.load()
        substeps["load_snapshot"] = finish_timing(snapshot_started_perf, snapshot_started_at)
        startup_timing = finish_timing(
            started_perf,
            started_at,
            details={"cache_source": "local_snapshot"},
            substeps=substeps,
        )
        return ServingStoreLoadResult(
            store=store,
            startup_timing=startup_timing,
            loaded_from="local_snapshot",
        )

    hana_error = None
    hana_started_perf = perf_counter()
    hana_started_at = utc_now_iso()
    try:
        store = _load_from_hana(config)
        substeps["load_hana"] = finish_timing(
            hana_started_perf,
            hana_started_at,
            details={"table": config.hana_table, "schema": config.hana_schema or None},
        )
        snapshot_saved = True
        snapshot_error = None
        snapshot_started_perf = perf_counter()
        snapshot_started_at = utc_now_iso()
        try:
            snapshot.save(
                store,
                metadata={
                    "cache_source": "hana",
                    "hana_table": config.hana_table,
                    "hana_schema": config.hana_schema,
                },
            )
            substeps["save_snapshot"] = finish_timing(snapshot_started_perf, snapshot_started_at)
        except Exception as exc:  # noqa: BLE001 - cache persistence must not fail startup
            snapshot_saved = False
            # Startup details can be shown to clients: keep only the class name.
            snapshot_error = type(exc).__name__
            logger.warning("Unable to persist metal composition snapshot: %s", exc)
            substeps["save_snapshot"] = finish_timing(
                snapshot_started_perf,
                snapshot_started_at,
                status="failed",
                details={"error": snapshot_error},
            )
        startup_timing = finish_timing(
            started_perf,
            started_at,
            details={
                "cache_source": "hana",
                "snapshot_saved": snapshot_saved,
                **({"snapshot_error": snapshot_error} if snapshot_error else {}),
            },
            substeps=substeps,
        )
        return ServingStoreLoadResult(store=store, startup_timing=startup_timing, loaded_from="hana")
    except ServingTableNotLoadedError as exc:
        # HANA works but holds no Material Master yet (new instance or
        # cleared table). That is the true state of the data, so the local
        # snapshot, which may come from another instance, is not used: the
        # API starts with an empty item list and the Settings page upload
        # (or api/scripts/refresh_metal_composition_hana.py) fills the table.
        logger.warning(
            "%s Starting with an empty item list. Upload the Material Master on the "
            "Settings page or run api/scripts/refresh_metal_composition_hana.py.",
            exc,
        )
        substeps["load_hana"] = finish_timing(
            hana_started_perf,
            hana_started_at,
            status="empty",
            details={"table": config.hana_table, "schema": config.hana_schema or None},
        )
        store = build_empty_serving_store(
            metadata={
                "source": "hana",
                "hana_schema": config.hana_schema,
                "hana_table": config.hana_table,
                "row_count": 0,
                "serving_table_loaded": False,
            }
        )
        startup_timing = finish_timing(
            started_perf,
            started_at,
            details={"cache_source": "hana_empty"},
            substeps=substeps,
        )
        return ServingStoreLoadResult(store=store, startup_timing=startup_timing, loaded_from="hana_empty")
    except Exception as exc:  # noqa: BLE001 - fallback path should catch everything
        # Startup details can be shown to clients: keep only the class name.
        hana_error = type(exc).__name__
        logger.warning(
            "HANA serving-store load failed, attempting transitional local snapshot fallback: %s",
            exc,
        )
        substeps["load_hana"] = finish_timing(
            hana_started_perf,
            hana_started_at,
            status="failed",
            details={"error": hana_error},
        )

    snapshot_started_perf = perf_counter()
    snapshot_started_at = utc_now_iso()
    try:
        store = _load_from_snapshot(config)
        substeps["load_snapshot"] = finish_timing(
            snapshot_started_perf,
            snapshot_started_at,
            details={"fallback_reason": hana_error},
        )
        startup_timing = finish_timing(
            started_perf,
            started_at,
            details={"cache_source": "local_snapshot", "fallback_reason": hana_error},
            substeps=substeps,
        )
        return ServingStoreLoadResult(
            store=store,
            startup_timing=startup_timing,
            loaded_from="local_snapshot",
        )
    except Exception as snapshot_exc:  # noqa: BLE001 - expose both failures together
        substeps["load_snapshot"] = finish_timing(
            snapshot_started_perf,
            snapshot_started_at,
            status="failed",
            details={"error": str(snapshot_exc)},
        )
        raise RuntimeError(
            "Unable to load metal composition serving store from HANA or local snapshot. "
            f"hana_error={hana_error}; snapshot_error={snapshot_exc}"
        ) from snapshot_exc


@lru_cache(maxsize=1)
def get_workbook_store() -> WorkbookStore:
    """Return the workbook-backed store used by refresh jobs or explicit local mode."""

    logger.warning(
        "Using workbook-backed serving store compatibility path. This should be reserved for tests or explicit admin workflows."
    )
    return WorkbookStore.from_settings(get_settings())
