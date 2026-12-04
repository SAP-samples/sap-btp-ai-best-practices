"""Read-only adapters for the approved DPP sample exports.

The adapters deliberately stop at source decoding. Identity resolution,
cross-file joins, governance, persistence, and API access belong to later
layers and are not implemented here.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Iterator, Mapping, Protocol, runtime_checkable

from openpyxl import load_workbook

DPP_CONTRACT_SHEET = "DPP_Data_Model"
PREFERRED_EXPORT_FOLDER = "3.1.2 Preferred source (SAP to label supplier)"
ALTERNATIVE_EXPORT_FOLDER = "3.1.3 Alternative source (SAP tables and CDS views)"
LABEL_SUPPLIER_FILENAME = re.compile(
    r"^TRPO4_(?P<date>\d{6})-(?P<time>\d{6})-(?P<purchase_order>\d+)\.CSV$"
)
XLSX_TIMESTAMP = re.compile(r"(?P<date>20\d{6})_(?P<time>\d{6})")


@dataclass(frozen=True)
class SourceDescriptor:
    """Describe one immutable export source.

    Attributes:
        source_type: Stable adapter-level source name.
        source_path: Absolute path of the decoded export.
        content_hash: SHA-256 of the source bytes or normalized logical sheet.
        schema_fingerprint: SHA-256 of the ordered normalized column names.
        observed_at: Timestamp encoded by the export filename, when available.
        metadata: Small source-specific metadata such as sheet or natural keys.
    """

    source_type: str
    source_path: Path
    content_hash: str
    schema_fingerprint: str
    observed_at: datetime | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RecordEnvelope:
    """Carry one source record without applying business interpretation.

    Attributes:
        source: Descriptor shared by records from the same source.
        record_locator: Auditable row locator within the source.
        natural_key: Source-native key values in declared key order.
        values: Ordered-header mapping containing the decoded raw cell values.
    """

    source: SourceDescriptor
    record_locator: str
    natural_key: tuple[str, ...]
    values: Mapping[str, Any]


@runtime_checkable
class SourceAdapter(Protocol):
    """Define the common read-only source adapter boundary."""

    def probe(self, path: str | Path) -> SourceDescriptor:
        """Validate and describe a source without yielding its records."""

    def iter_records(self, path: str | Path) -> Iterator[RecordEnvelope]:
        """Yield decoded source records in deterministic source order."""


def _sha256_bytes(value: bytes) -> str:
    """Return a hexadecimal SHA-256 digest for bytes."""
    return hashlib.sha256(value).hexdigest()


def _json_digest(value: Any) -> str:
    """Return a deterministic SHA-256 digest for JSON-compatible data."""
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _normalized_scalar(value: Any) -> Any:
    """Convert workbook values into deterministic JSON-compatible values."""
    if isinstance(value, datetime):
        return value.isoformat(timespec="microseconds")
    if isinstance(value, (date, time)):
        return value.isoformat()
    return value


def _schema_fingerprint(headers: list[str]) -> str:
    """Hash ordered headers so schema drift is detected deterministically."""
    return _json_digest(headers)


def _require_file(path: str | Path) -> Path:
    """Resolve a path and require it to identify a regular file."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise ValueError(f"Source is not a file: {resolved}")
    return resolved


def _require_parent(path: Path, allowed_folders: tuple[str, ...]) -> None:
    """Require a source file to live directly in an approved export folder."""
    if path.parent.name not in allowed_folders:
        allowed = ", ".join(allowed_folders)
        raise ValueError(f"Source must be directly inside: {allowed}")


def _observed_at(value: re.Match[str]) -> datetime:
    """Parse an export filename date and time match into a naive timestamp."""
    date_value = value.group("date")
    format_string = "%y%m%d%H%M%S" if len(date_value) == 6 else "%Y%m%d%H%M%S"
    return datetime.strptime(date_value + value.group("time"), format_string)


def _disambiguate_headers(raw_headers: list[Any]) -> list[str]:
    """Create deterministic keys, ordinalizing every duplicated header."""
    names = [str(value).strip() if value is not None else "" for value in raw_headers]
    totals: dict[str, int] = {}
    for name in names:
        if name:
            totals[name] = totals.get(name, 0) + 1

    occurrences: dict[str, int] = {}
    headers: list[str] = []
    for column_number, name in enumerate(names, start=1):
        if not name:
            headers.append(f"column#{column_number}")
            continue
        if totals[name] == 1:
            headers.append(name)
            continue
        occurrences[name] = occurrences.get(name, 0) + 1
        headers.append(f"{name}#{occurrences[name]}")
    return headers


def _natural_key(values: Mapping[str, Any], fields: tuple[str, ...]) -> tuple[str, ...]:
    """Read configured natural-key fields as lossless strings."""
    return tuple("" if values[field] is None else str(values[field]) for field in fields)


def find_contract_workbook(root: str | Path) -> Path:
    """Locate the DPP contract workbook at the top level of a bundle root.

    The contract is identified by its content, not by its file name: it is the
    single top-level ``.xlsx`` (Excel lock files ``~$*`` excluded) containing a
    ``DPP_Data_Model`` sheet. The full F001-F096 validation happens later in
    :class:`DppDataModelAdapter`.

    Args:
        root: Bundle root directory.

    Returns:
        Path of the contract workbook.

    Raises:
        ValueError: If no workbook or more than one workbook has the sheet.
    """
    candidates = []
    for path in sorted(Path(root).glob("*.xlsx")):
        if path.name.startswith("~$") or not path.is_file():
            continue
        workbook = load_workbook(path, read_only=True)
        try:
            if DPP_CONTRACT_SHEET in workbook.sheetnames:
                candidates.append(path)
        finally:
            workbook.close()
    if len(candidates) != 1:
        found = ", ".join(path.name for path in candidates) or "none"
        raise ValueError(
            f"Bundle root needs exactly one .xlsx with a {DPP_CONTRACT_SHEET} "
            f"sheet; found: {found}"
        )
    return candidates[0]


class DppDataModelAdapter:
    """Read the canonical ``DPP_Data_Model`` sheet as 96 contract records."""

    sheet_name = DPP_CONTRACT_SHEET
    header_row = 3

    def _read_table(self, path: Path) -> tuple[list[str], list[dict[str, Any]]]:
        """Read, normalize, and validate the canonical contract table."""
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            if self.sheet_name not in workbook.sheetnames:
                raise ValueError(f"Missing required sheet: {self.sheet_name}")
            worksheet = workbook[self.sheet_name]
            raw_headers = [
                cell.value for cell in next(
                    worksheet.iter_rows(
                        min_row=self.header_row,
                        max_row=self.header_row,
                    )
                )
            ]
            while raw_headers and raw_headers[-1] in (None, ""):
                raw_headers.pop()
            headers = _disambiguate_headers(raw_headers)
            rows: list[dict[str, Any]] = []
            for row in worksheet.iter_rows(min_row=self.header_row + 1, values_only=True):
                values = list(row[: len(headers)])
                if not any(value is not None for value in values):
                    continue
                rows.append(dict(zip(headers, values)))
        finally:
            workbook.close()

        expected_ids = [f"F{number:03d}" for number in range(1, 97)]
        actual_ids = [str(row.get("Field ID", "")) for row in rows]
        if actual_ids != expected_ids:
            raise ValueError("DPP_Data_Model must contain exactly F001-F096 in order")
        return headers, rows

    def probe(self, path: str | Path) -> SourceDescriptor:
        """Validate the contract sheet and return its normalized descriptor."""
        source_path = _require_file(path)
        headers, rows = self._read_table(source_path)
        normalized_table = {
            "sheet": self.sheet_name,
            "headers": headers,
            "rows": [
                [_normalized_scalar(row[header]) for header in headers]
                for row in rows
            ],
        }
        return SourceDescriptor(
            source_type="dpp_data_model",
            source_path=source_path,
            content_hash=_json_digest(normalized_table),
            schema_fingerprint=_schema_fingerprint(headers),
            metadata={
                "sheet": self.sheet_name,
                "record_count": "96",
                "hash_scope": "normalized_sheet_values",
                "natural_key": "Field ID",
            },
        )

    def iter_records(self, path: str | Path) -> Iterator[RecordEnvelope]:
        """Yield the 96 canonical DPP field definitions."""
        source_path = _require_file(path)
        descriptor = self.probe(source_path)
        _, rows = self._read_table(source_path)
        for row_number, values in enumerate(rows, start=self.header_row + 1):
            yield RecordEnvelope(
                source=descriptor,
                record_locator=f"{self.sheet_name}!{row_number}",
                natural_key=(str(values["Field ID"]),),
                values=values,
            )


class LabelSupplierCsvExportAdapter:
    """Read one approved semicolon-delimited ``TRPO4`` label snapshot."""

    natural_key_fields = ("Order Number", "Position")

    def _validate_path(self, path: str | Path) -> tuple[Path, re.Match[str]]:
        """Validate the preferred-folder location and label-supplier filename."""
        source_path = _require_file(path)
        _require_parent(source_path, (PREFERRED_EXPORT_FOLDER,))
        match = LABEL_SUPPLIER_FILENAME.fullmatch(source_path.name)
        if match is None:
            raise ValueError("Expected TRPO4_YYMMDD-HHMMSS-PO.CSV filename")
        return source_path, match

    def _headers(self, source_path: Path) -> tuple[list[str], bool]:
        """Read headers and remove only the optional trailing blank column."""
        with source_path.open(encoding="utf-8-sig", newline="") as stream:
            raw_headers = next(csv.reader(stream, delimiter=";"), None)
        if raw_headers is None:
            raise ValueError("Label-supplier export is empty")
        has_trailing_blank = bool(raw_headers and raw_headers[-1] == "")
        headers = raw_headers[:-1] if has_trailing_blank else raw_headers
        if any(header == "" for header in headers):
            raise ValueError("Only a trailing blank label-supplier column is supported")
        missing_keys = set(self.natural_key_fields) - set(headers)
        if missing_keys:
            raise ValueError(f"Missing label-supplier natural-key columns: {sorted(missing_keys)}")
        return headers, has_trailing_blank

    def probe(self, path: str | Path) -> SourceDescriptor:
        """Validate and fingerprint a preferred label-supplier CSV snapshot."""
        source_path, match = self._validate_path(path)
        headers, _ = self._headers(source_path)
        return SourceDescriptor(
            source_type="label_supplier_csv_export",
            source_path=source_path,
            content_hash=_sha256_bytes(source_path.read_bytes()),
            schema_fingerprint=_schema_fingerprint(headers),
            observed_at=_observed_at(match),
            metadata={
                "delimiter": ";",
                "purchase_order": match.group("purchase_order"),
                "natural_key": ",".join(self.natural_key_fields),
            },
        )

    def iter_records(self, path: str | Path) -> Iterator[RecordEnvelope]:
        """Yield label-supplier rows while preserving every source value as text."""
        source_path, _ = self._validate_path(path)
        descriptor = self.probe(source_path)
        headers, has_trailing_blank = self._headers(source_path)
        with source_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter=";")
            next(reader)
            for row_number, row in enumerate(reader, start=2):
                if has_trailing_blank:
                    if not row or row[-1] != "":
                        raise ValueError(
                            f"Expected empty trailing column at CSV row {row_number}"
                        )
                    row = row[:-1]
                if len(row) != len(headers):
                    raise ValueError(f"Unexpected column count at CSV row {row_number}")
                values = dict(zip(headers, row))
                yield RecordEnvelope(
                    source=descriptor,
                    record_locator=f"row:{row_number}",
                    natural_key=_natural_key(values, self.natural_key_fields),
                    values=values,
                )


class S4XlsxExportAdapter:
    """Read one configured S/4 table or CDS-view XLSX export."""

    def __init__(
        self,
        *,
        natural_key_fields: tuple[str, ...] = (),
        required_fields: tuple[str, ...] = (),
        sheet_name: str = "Data",
        source_type: str = "s4_xlsx_export",
        header_layout: str = "technical_display",
        expose_technical_headers: bool = False,
    ) -> None:
        """Configure source-native keys and the worksheet to decode.

        Args:
            natural_key_fields: Final disambiguated header keys used per record.
            required_fields: Additional source columns required by the mapping.
            sheet_name: Workbook sheet containing the exported rows.
            source_type: Stable source label carried by every record.
            header_layout: ``legacy`` for one header row or
                ``technical_display`` for SAP technical and display rows.
            expose_technical_headers: Use row-one technical names instead of
                row-two display names for two-row exports.
        """
        if header_layout not in {"legacy", "technical_display"}:
            raise ValueError(f"Unsupported XLSX header layout: {header_layout}")
        self.natural_key_fields = natural_key_fields
        self.required_fields = required_fields
        self.sheet_name = sheet_name
        self.source_type = source_type
        self.header_layout = header_layout
        self.expose_technical_headers = expose_technical_headers

    def _validate_path(self, path: str | Path) -> Path:
        """Validate XLSX type, temporary-file exclusion, and source folder."""
        source_path = _require_file(path)
        _require_parent(
            source_path,
            (PREFERRED_EXPORT_FOLDER, ALTERNATIVE_EXPORT_FOLDER),
        )
        if source_path.name.startswith("~$"):
            raise ValueError("Temporary Excel lock files are not export sources")
        if source_path.suffix.lower() != ".xlsx":
            raise ValueError("Expected an XLSX export")
        return source_path

    def _headers(self, source_path: Path) -> tuple[list[str], list[str], int]:
        """Read exposed and technical headers plus the first source data row."""
        workbook = load_workbook(source_path, read_only=True, data_only=True)
        try:
            if self.sheet_name not in workbook.sheetnames:
                raise ValueError(f"Missing required sheet: {self.sheet_name}")
            worksheet = workbook[self.sheet_name]
            technical_headers = [
                cell.value for cell in next(
                    worksheet.iter_rows(min_row=1, max_row=1)
                )
            ]
            if self.header_layout == "technical_display":
                display_headers = [
                    cell.value for cell in next(
                        worksheet.iter_rows(min_row=2, max_row=2)
                    )
                ]
                raw_headers = (
                    technical_headers
                    if self.expose_technical_headers
                    else display_headers
                )
                data_row = 3
            else:
                raw_headers = technical_headers
                data_row = 2
        finally:
            workbook.close()
        headers = _disambiguate_headers(raw_headers)
        technical = _disambiguate_headers(technical_headers)
        missing_keys = set((*self.natural_key_fields, *self.required_fields)) - set(headers)
        if missing_keys:
            raise ValueError(f"Missing required XLSX columns: {sorted(missing_keys)}")
        return headers, technical, data_row

    def probe(self, path: str | Path) -> SourceDescriptor:
        """Validate and fingerprint an approved S/4 XLSX export."""
        source_path = self._validate_path(path)
        headers, technical_headers, data_row = self._headers(source_path)
        timestamp_match = XLSX_TIMESTAMP.search(source_path.name)
        return SourceDescriptor(
            source_type=self.source_type,
            source_path=source_path,
            content_hash=_sha256_bytes(source_path.read_bytes()),
            schema_fingerprint=_schema_fingerprint(headers),
            observed_at=(
                _observed_at(timestamp_match)
                if timestamp_match is not None
                else None
            ),
            metadata={
                "sheet": self.sheet_name,
                "natural_key": ",".join(self.natural_key_fields),
                "header_layout": self.header_layout,
                "exposed_header_row": (
                    "technical" if self.expose_technical_headers else "display"
                ) if self.header_layout == "technical_display" else "legacy",
                "technical_schema_fingerprint": _schema_fingerprint(
                    technical_headers
                ),
                "data_row": str(data_row),
            },
        )

    def iter_records(self, path: str | Path) -> Iterator[RecordEnvelope]:
        """Yield non-empty XLSX rows using ordinal duplicate-header keys."""
        source_path = self._validate_path(path)
        descriptor = self.probe(source_path)
        headers, _, data_row = self._headers(source_path)
        workbook = load_workbook(source_path, read_only=True, data_only=True)
        try:
            worksheet = workbook[self.sheet_name]
            for row_number, row in enumerate(
                worksheet.iter_rows(min_row=data_row, values_only=True),
                start=data_row,
            ):
                values_list = list(row[: len(headers)])
                if not any(value is not None for value in values_list):
                    continue
                values = dict(zip(headers, values_list))
                yield RecordEnvelope(
                    source=descriptor,
                    record_locator=f"{self.sheet_name}!{row_number}",
                    natural_key=_natural_key(values, self.natural_key_fields),
                    values=values,
                )
        finally:
            workbook.close()


def _s4_natural_keys(filename: str) -> tuple[str, ...]:
    """Return the minimal source-native key configuration for a known export."""
    mappings = (
        (
            "EXPORT_ZDPP_LABEL_CMAT_",
            ("Material", "Cert. Type", "Sequence number"),
        ),
        ("EXPORT_ZC_DPP_QM_CO2_SCOPE3_CUBE_", ("Purchase Order", "Material")),
        ("EXPORT_CLN_MM_CERT_MAT", ("MATERIAL", "CERT_TYPE")),
        ("EXPORT_EINA_", ("Purchasing Info Rec.",)),
        ("EXPORT_EKKO_", ("Purchasing Document",)),
        (
            "EXPORT_EKPA_",
            ("Purchasing Document", "Item", "Partner Function", "Partner counter"),
        ),
        ("EXPORT_EKPO_", ("Purchasing Document", "Item#1")),
        ("EXPORT_LFA1_", ("Supplier",)),
        ("EXPORT_MAKT_", ("Material", "Language Key")),
        ("EXPORT_MARA_", ("Material#1",)),
        (
            "EXPORT_MAST_",
            ("Material", "Plant", "BOM Usage", "Alternative BOM"),
        ),
        (
            "EXPORT_STKO_",
            ("BOM category", "Bill of Material", "Alternative BOM", "Counter"),
        ),
        (
            "EXPORT_STPO_",
            ("BOM category#1", "Bill of Material", "Item node#1", "Counter#1"),
        ),
        (
            "EXPORT_WRF_CARE_CODES_",
            ("Textile Care Types", "Ctry/Reg. Group", "Int. Textile Care Code"),
        ),
        (
            "EXPORT_WRF_CCODES_REG_T_",
            ("Textile Care Types", "Std. Textile Care Code", "Language Key"),
        ),
        ("EXPORT_WRF_FIBER_CODES_", ("Textile Fiber Code",)),
        (
            "EXPORT_WRF_FIBER_CODEST_",
            ("Textile Fiber Code", "Language Key"),
        ),
        (
            "EXPORT_WRF_TEXTILE_FIBR_",
            (
                "Material",
                "Textile Component Position",
                "Textile Fiber Position",
            ),
        ),
        (
            "EXPORT_ZC_DPP_QM_RECYCLED_BOM_",
            ("Plant", "Material", "Kz Multipart"),
        ),
        (
            "EXPORT_ZC_DPP_QM_RECYCLED_SUM_",
            ("Plant", "Material", "Kz Multipart"),
        ),
        ("EXPORT_ZDPP_MATKL_MP_", ("Material Group", "Multipart")),
    )
    for prefix, fields in mappings:
        if filename.startswith(prefix):
            return fields
    return ()


def _s4_required_fields(filename: str) -> tuple[str, ...]:
    """Return non-key source columns required by a known mapping."""

    if filename.startswith("EXPORT_ZDPP_LABEL_CMAT_"):
        return ("Zertificate Name", "Zertificate Text")
    return ()


def _s4_logical_source(filename: str) -> str:
    """Return the logical S/4 source name used for duplicate detection."""

    stem = Path(filename).stem
    stem = re.sub(r"_MERGED(?=_20\d{6}_\d{6}$)", "", stem)
    stem = re.sub(r"_?20\d{6}_\d{6}$", "", stem)
    source = stem.removeprefix("EXPORT_")
    if source in {"ZC_DPP_QM_RECYCLED_BOM", "ZC_DPP_QM_RECYCLED_SUM"}:
        return "RECYCLED_BOM"
    return source


def _s4_adapter(path: Path) -> S4XlsxExportAdapter:
    """Build the explicit header and key contract for one active S/4 export."""

    return S4XlsxExportAdapter(
        natural_key_fields=_s4_natural_keys(path.name),
        required_fields=_s4_required_fields(path.name),
        header_layout="technical_display",
        expose_technical_headers=path.name.startswith("EXPORT_CLN_MM_CERT_MAT"),
    )


class ExportBundleAdapter:
    """Enumerate only the approved workbook and 3.1.2/3.1.3 exports."""

    def __init__(self, sample_root: str | Path) -> None:
        """Bind the adapter to the ``3.1 SAMPLE DATA`` directory.

        Args:
            sample_root: Directory containing the canonical workbook and the
                approved 3.1.2 and 3.1.3 direct child folders.
        """
        self.sample_root = Path(sample_root).resolve()
        if not self.sample_root.is_dir():
            raise ValueError(f"Sample root is not a directory: {self.sample_root}")
        required = (
            self.sample_root / PREFERRED_EXPORT_FOLDER,
            self.sample_root / ALTERNATIVE_EXPORT_FOLDER,
        )
        missing = [path.name for path in required if not path.exists()]
        if missing:
            raise ValueError(f"Approved source bundle is incomplete: {missing}")
        self.contract_workbook = find_contract_workbook(self.sample_root)

    def _sources(self) -> Iterator[tuple[SourceAdapter, Path]]:
        """Yield adapter/path pairs without recursively scanning other folders."""
        yield DppDataModelAdapter(), self.contract_workbook

        preferred = self.sample_root / PREFERRED_EXPORT_FOLDER
        label_paths = sorted(preferred.glob("TRPO4_*.CSV"))
        preferred_xlsx = [
            path
            for path in sorted(preferred.glob("*.xlsx"))
            if not path.name.startswith("~$")
        ]
        if not label_paths or not preferred_xlsx:
            raise ValueError("Preferred source requires label-supplier CSV and S/4 XLSX exports")
        for path in label_paths:
            yield LabelSupplierCsvExportAdapter(), path
        for path in preferred_xlsx:
            yield _s4_adapter(path), path

        alternative = self.sample_root / ALTERNATIVE_EXPORT_FOLDER
        alternative_xlsx = [
            path
            for path in sorted(alternative.glob("*.xlsx"))
            if not path.name.startswith("~$")
        ]
        if not alternative_xlsx:
            raise ValueError("Alternative source requires S/4 XLSX exports")

        logical_sources: dict[str, Path] = {}
        for path in (*preferred_xlsx, *alternative_xlsx):
            logical_source = _s4_logical_source(path.name)
            if logical_source in logical_sources:
                first = logical_sources[logical_source]
                raise ValueError(
                    "Multiple active workbooks for logical S/4 source "
                    f"{logical_source}: {first.name}, {path.name}"
                )
            logical_sources[logical_source] = path

        for path in alternative_xlsx:
            yield _s4_adapter(path), path

    def probe(self) -> tuple[SourceDescriptor, ...]:
        """Return descriptors for every approved source in deterministic order."""
        return tuple(adapter.probe(path) for adapter, path in self._sources())

    def iter_records(self) -> Iterator[RecordEnvelope]:
        """Yield records from every approved source in deterministic order."""
        for adapter, path in self._sources():
            yield from adapter.iter_records(path)
