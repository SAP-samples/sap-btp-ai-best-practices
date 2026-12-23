#!/usr/bin/env python3
"""Annotate a decision workbook with matches from the real local ECN and BOM exports.

This intentionally reads only the non-mocked source exports already present in the
repository. It does not connect to HANA or any external system.

Usage:
    python scripts/match_decision_data.py
    python scripts/match_decision_data.py --output "Decision data - matched.xlsx"
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

DEFAULT_DECISION_WORKBOOK = Path("Decision data.xlsx")
DEFAULT_ECN_EXPORT = Path("data/anonymized/new_16-09/ECN_full.json")
DEFAULT_BOM_WORKBOOK = Path("data/anonymized/EBOM MBOM_Q900V_04.09.2026.xlsx")
DEFAULT_OUTPUT = Path("Decision data - matched.xlsx")

NON_ALPHANUMERIC = re.compile(r"[^A-Z0-9]+")
ECN_NUMBER = re.compile(r"^ECN(\d{6})$")
MBOM_ECN_NUMBER = re.compile(r"^[A-Z]{4}(\d{6})[0-9A-Z]{0,2}$")
REFERENCE_FAMILY = re.compile(r"^([A-Z]{2,4}\d{6})[A-Z0-9]$")
TOKEN = re.compile(r"[A-Z0-9]+")

# Terms that describe a broad product family rather than a useful distinction for
# a description-only match. They never produce a description-only match by themselves.
GENERIC_DESCRIPTION_TOKENS = frozenset(
    {
        "AIR",
        "AUTOCOLLANT",
        "COMPRESSED",
        "DECALCOMANIE",
        "GASKET",
        "HOSE",
        "PIPE",
        "STICKER",
        "STICKERS",
        "SUPPORT",
        "TUBE",
        "TUBES",
    }
)


@dataclass(frozen=True)
class BomEntry:
    """One reference-bearing cell in a real BOM row."""

    sheet: str
    row: int
    column: str
    identifier: str
    description: str
    ecns: tuple[str, ...]


@dataclass(frozen=True)
class JsonMaterialEntry:
    """A material/reference mentioned within an ECN record."""

    ecn: str
    role: str


@dataclass(frozen=True)
class DescriptionCandidate:
    """A deliberately non-confirming description-based candidate."""

    score: float
    entry: BomEntry


def text(value: object) -> str:
    """Render an Excel or JSON scalar as trimmed display text."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def normalized(value: object) -> str:
    """Compare identifiers case-, punctuation-, and accent-insensitively."""
    ascii_value = (
        unicodedata.normalize("NFKD", text(value))
        .encode("ascii", "ignore")
        .decode("ascii")
        .upper()
    )
    return NON_ALPHANUMERIC.sub("", ascii_value)


def normalized_ecn(value: object) -> str | None:
    """Return a valid ECN value, never treating project labels as ECNs."""
    candidate = normalized(value)
    return candidate if ECN_NUMBER.fullmatch(candidate) else None


def ecn_from_change_code(value: object) -> str | None:
    """Apply the same direct/MBOM ECN interpretation as the BOM data contract."""
    candidate = normalized(value)
    if ECN_NUMBER.fullmatch(candidate):
        return candidate
    match = MBOM_ECN_NUMBER.fullmatch(candidate)
    return f"ECN{match.group(1)}" if match else None


def description_tokens(value: object) -> frozenset[str]:
    """Return the useful comparison tokens in a designation."""
    ascii_value = (
        unicodedata.normalize("NFKD", text(value))
        .encode("ascii", "ignore")
        .decode("ascii")
        .upper()
    )
    return frozenset(TOKEN.findall(ascii_value)) - GENERIC_DESCRIPTION_TOKENS


def reference_variants(value: object) -> tuple[tuple[str, bool], ...]:
    """Return exact and reference-token forms of a system material identifier.

    Real 130% EBOM component cells sometimes append a drawing suffix such as
    ``"QKX4741420 ZVD 000 02"``. Its first token remains an exact supplied
    reference, so it is indexed as a *reference token* in addition to the full
    component value. The boolean says whether the variant came from that token.
    """
    raw = text(value)
    full = normalized(raw)
    values: list[tuple[str, bool]] = [(full, False)] if full else []
    pieces = TOKEN.findall(raw.upper())
    if len(pieces) > 1:
        first = normalized(pieces[0])
        # Avoid treating a position number as a reference token.
        if first and re.fullmatch(r"(?:[A-Z]{2,4}\d{5,}[A-Z0-9]*|\d{6,}[A-Z0-9]*)", first):
            values.append((first, True))
    return tuple(dict.fromkeys(values))


def reference_family(value: object) -> str | None:
    """Return a revision-independent reference stem when the format supports it."""
    match = REFERENCE_FAMILY.fullmatch(normalized(value))
    return match.group(1) if match else None


def role_for_json_path(path: str) -> str:
    """Give a readable, bounded source role for an ECN JSON material mention."""
    if "/ResultingObjects/" in path:
        return "resulting object"
    if "/AffectedObjects/" in path:
        return "affected object"
    return "ECN JSON object"


def json_material_index(records: Iterable[dict[str, object]]) -> dict[str, tuple[JsonMaterialEntry, ...]]:
    """Index material-like nested Number values without indexing ECN/task numbers."""
    index: dict[str, list[JsonMaterialEntry]] = defaultdict(list)

    def visit(value: object, path: str, root_ecn: str) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                visit(nested, f"{path}/{key}", root_ecn)
            return
        if isinstance(value, list):
            for position, nested in enumerate(value):
                visit(nested, f"{path}/{position}", root_ecn)
            return
        if not isinstance(value, (str, int, float)) or not path.endswith("/Number"):
            return

        candidate = text(value)
        # Materials/reference codes are at least six characters. This omits short
        # change-task numbers while retaining numeric material references.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{5,}", candidate):
            return
        if normalized_ecn(candidate):
            return
        item = JsonMaterialEntry(root_ecn, role_for_json_path(path))
        for key, _is_token in reference_variants(candidate):
            index[key].append(item)

    for record in records:
        root_ecn = text(record.get("Number"))
        if root_ecn:
            visit(record, "", root_ecn)

    return {
        key: tuple(dict.fromkeys(entries))
        for key, entries in index.items()
    }


def find_header_index(headers: list[str], *accepted: str) -> int | None:
    """Locate an input header after the same normalization used for its data."""
    positions = {normalized(header): index for index, header in enumerate(headers) if text(header)}
    for header in accepted:
        if header in positions:
            return positions[header]
    return None


def value_at(row: tuple[object, ...], index: int | None) -> str:
    """Read an optional cell from a streamed tuple."""
    return text(row[index]) if index is not None and index < len(row) else ""


def load_bom_index(path: Path) -> tuple[dict[str, tuple[BomEntry, ...]], dict[str, tuple[BomEntry, ...]], dict[str, tuple[BomEntry, ...]], tuple[BomEntry, ...]]:
    """Read BOM material/reference, ECN, reference-family, and description indexes."""
    by_reference: dict[str, list[BomEntry]] = defaultdict(list)
    by_ecn: dict[str, list[BomEntry]] = defaultdict(list)
    by_family: dict[str, list[BomEntry]] = defaultdict(list)
    description_entries: list[BomEntry] = []

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for worksheet in workbook.worksheets:
            if worksheet.title == "BOM Logic":
                continue
            rows = worksheet.values
            headers = [text(cell) for cell in next(rows, ())]
            component_index = find_header_index(headers, "COMPONENT", "COMPONENTNUMBER")
            item_index = find_header_index(headers, "ITEM")
            description_index = find_header_index(
                headers,
                "ITEMDESIGNATION",
                "OBJECTDESCRIPTION",
                "COMPONENTNAME",
            )
            change_indexes = [
                index
                for index, header in enumerate(headers)
                if normalized(header) in {
                    "NOOFMODIFICATION",
                    "CHANGENO",
                    "CHGNOTO",
                    "ATTHENUMBEROFMODIF",
                }
            ]

            # The MBOM's Item is a parent assembly, but it is still a valid
            # material/reference check requested by the user. Numeric position
            # columns on the other sheets are never indexed as Item identifiers.
            identifier_columns: list[tuple[str, int | None]] = [("Component", component_index)]
            if worksheet.title == "MBOM 130% KM_Q900VPXA_PXA":
                identifier_columns.append(("Item (assembly)", item_index))

            seen_rows: set[tuple[str, int, str, str]] = set()
            for row_number, row in enumerate(rows, start=2):
                description = value_at(row, description_index)
                ecns = tuple(
                    sorted(
                        {
                            ecn
                            for index in change_indexes
                            if (ecn := ecn_from_change_code(value_at(row, index)))
                        }
                    )
                )
                for column, index in identifier_columns:
                    identifier = value_at(row, index)
                    if not identifier:
                        continue
                    entry = BomEntry(worksheet.title, row_number, column, identifier, description, ecns)
                    row_key = (worksheet.title, row_number, column, normalized(identifier))
                    if row_key in seen_rows:
                        continue
                    seen_rows.add(row_key)
                    for reference, _is_token in reference_variants(identifier):
                        by_reference[reference].append(entry)
                    family = reference_family(identifier)
                    if family:
                        by_family[family].append(entry)
                    if description and column == "Component":
                        description_entries.append(entry)
                    for ecn in ecns:
                        by_ecn[ecn].append(entry)
    finally:
        workbook.close()

    def freeze(index: dict[str, list[BomEntry]]) -> dict[str, tuple[BomEntry, ...]]:
        return {key: tuple(dict.fromkeys(entries)) for key, entries in index.items()}

    return freeze(by_reference), freeze(by_ecn), freeze(by_family), tuple(description_entries)


def description_candidates(query: str, entries: tuple[BomEntry, ...]) -> tuple[DescriptionCandidate, ...]:
    """Return high-specificity description candidates, never confirmed matches.

    Exact normalized designations are accepted only when they are meaningful
    (at least two useful tokens and twelve characters). Otherwise, at least
    three distinctive shared tokens and 80% Dice overlap are required.
    """
    query_normalized = normalized(query)
    query_tokens = description_tokens(query)
    if len(query_normalized) < 12 or len(query_tokens) < 2:
        return ()

    candidates: list[DescriptionCandidate] = []
    for entry in entries:
        candidate_normalized = normalized(entry.description)
        candidate_tokens = description_tokens(entry.description)
        if not candidate_normalized or len(candidate_tokens) < 2:
            continue
        if query_normalized == candidate_normalized:
            candidates.append(DescriptionCandidate(1.0, entry))
            continue
        shared = len(query_tokens & candidate_tokens)
        dice = (2 * shared) / (len(query_tokens) + len(candidate_tokens))
        if shared >= 3 and dice >= 0.8:
            candidates.append(DescriptionCandidate(dice, entry))

    candidates.sort(
        key=lambda candidate: (
            -candidate.score,
            candidate.entry.sheet,
            candidate.entry.row,
            candidate.entry.identifier,
        )
    )
    # Several BOM layers can carry the same candidate. Retain no more than three
    # distinct source materials in the workbook to keep the output cell usable.
    selected: list[DescriptionCandidate] = []
    seen_materials: set[str] = set()
    for candidate in candidates:
        material = normalized(candidate.entry.identifier)
        if material in seen_materials:
            continue
        seen_materials.add(material)
        selected.append(candidate)
        if len(selected) == 3:
            break
    return tuple(selected)


def deduplicate_entries(entries: Iterable[BomEntry]) -> tuple[BomEntry, ...]:
    """Keep one deterministic copy of an indexed BOM source coordinate."""
    return tuple(
        dict.fromkeys(
            sorted(entries, key=lambda entry: (entry.sheet, entry.row, entry.column, entry.identifier))
        )
    )


def format_bom_entries(entries: Iterable[BomEntry], label: str) -> str:
    """Summarize up to three exact source coordinates with their ECN evidence."""
    unique = deduplicate_entries(entries)
    if not unique:
        return ""
    fragments: list[str] = []
    for entry in unique[:3]:
        ecn_text = f", {', '.join(entry.ecns)}" if entry.ecns else ""
        fragments.append(f"{entry.sheet} row {entry.row} ({entry.column}: {entry.identifier}{ecn_text})")
    extra = f"; +{len(unique) - 3} more BOM row(s)" if len(unique) > 3 else ""
    return f"{label}: " + "; ".join(fragments) + extra + "."


def format_json_entries(entries: Iterable[JsonMaterialEntry]) -> str:
    """Summarize the ECN JSON records that explicitly name the reference."""
    unique = tuple(dict.fromkeys(sorted(entries, key=lambda entry: (entry.ecn, entry.role))))
    if not unique:
        return ""
    fragments = [f"{entry.ecn} ({entry.role})" for entry in unique[:3]]
    extra = f"; +{len(unique) - 3} more" if len(unique) > 3 else ""
    return "ECN JSON reference: " + "; ".join(fragments) + extra + "."


def project_note(project: str) -> str:
    """Make the bounded Q900V project coverage visible in every positive result."""
    if "Q900" in normalized(project):
        return "Project alignment: input project includes Q900 and aligns with the Q900V BOM scope."
    if project:
        return (
            f"Project check: input project '{project}' is not an exact Q900V scope key; "
            "the result is a reference/ECN match only."
        )
    return "Project check: no project value was supplied; the result is a reference/ECN match only."


def system_match(
    *,
    reference: str,
    raw_reference: str,
    requested_ecn: str | None,
    project: str,
    description: str,
    bom_by_reference: dict[str, tuple[BomEntry, ...]],
    bom_by_ecn: dict[str, tuple[BomEntry, ...]],
    bom_by_family: dict[str, tuple[BomEntry, ...]],
    json_by_reference: dict[str, tuple[JsonMaterialEntry, ...]],
    description_entries: tuple[BomEntry, ...],
) -> tuple[str, str]:
    """Classify one decision row, prioritizing exact programmatic evidence."""
    references = tuple(dict.fromkeys(value for value in (reference, raw_reference) if value))
    exact_bom = deduplicate_entries(
        entry
        for candidate in references
        for entry in bom_by_reference.get(normalized(candidate), ())
    )
    json_entries = tuple(
        dict.fromkeys(
            item
            for candidate in references
            for item in json_by_reference.get(normalized(candidate), ())
        )
    )
    ecn_bom = bom_by_ecn.get(requested_ecn, ()) if requested_ecn else ()
    ecn_and_reference = tuple(
        entry for entry in exact_bom if requested_ecn and requested_ecn in entry.ecns
    )

    notes: list[str] = []
    if ecn_and_reference:
        notes.append(format_bom_entries(ecn_and_reference, "Exact ECN + reference/material in BOM"))
        if json_entries:
            notes.append(format_json_entries(json_entries))
        notes.append(project_note(project))
        return "YES — confirmed: ECN + reference/material", " ".join(note for note in notes if note)

    if exact_bom:
        notes.append(format_bom_entries(exact_bom, "Exact reference/material in BOM"))
        if requested_ecn:
            if ecn_bom:
                notes.append(
                    f"Input {requested_ecn} is also present in {len(ecn_bom)} BOM row(s), "
                    "but not on the listed reference/material row(s)."
                )
            else:
                notes.append(f"Input {requested_ecn} was not found in the supplied BOM ECN fields.")
        if json_entries:
            notes.append(format_json_entries(json_entries))
        notes.append(project_note(project))
        return "YES — confirmed: reference/material", " ".join(note for note in notes if note)

    if ecn_bom:
        notes.append(format_bom_entries(ecn_bom, f"Exact {requested_ecn} in BOM"))
        notes.append("The supplied reference/material was not found on those ECN BOM rows.")
        notes.append(project_note(project))
        return "YES — confirmed: ECN", " ".join(note for note in notes if note)

    if json_entries:
        notes.append(format_json_entries(json_entries))
        if requested_ecn:
            notes.append(f"Input {requested_ecn} was not found in the supplied BOM ECN fields.")
        notes.append(project_note(project))
        return "YES — confirmed: ECN JSON reference", " ".join(note for note in notes if note)

    family_entries = deduplicate_entries(
        entry
        for candidate in references
        if (family := reference_family(candidate))
        for entry in bom_by_family.get(family, ())
    )
    if family_entries:
        notes.append(
            format_bom_entries(
                family_entries,
                "Potential reference-revision match in BOM (same reference stem; final revision character differs)",
            )
        )
        notes.append(project_note(project))
        return "POSSIBLE — reference revision", " ".join(note for note in notes if note)

    candidates = description_candidates(description, description_entries)
    if candidates:
        candidate_text = "; ".join(
            f"{candidate.entry.sheet} row {candidate.entry.row} "
            f"({candidate.entry.identifier}: {candidate.entry.description}; score {candidate.score:.0%})"
            for candidate in candidates
        )
        notes.append(f"Potential description-only BOM match: {candidate_text}.")
        notes.append("Review required: the reference/material and ECN did not match exactly.")
        notes.append(project_note(project))
        return "POSSIBLE — description only", " ".join(note for note in notes if note)

    details = "No exact ECN, reference, or material match was found in the supplied real ECN export and Q900V BOM."
    if requested_ecn:
        details += f" Input {requested_ecn} was not found in the supplied BOM ECN fields."
    if project:
        details += f" Project '{project}' is outside the directly comparable Q900V scope."
    return "NO — no match found", details


SPREADSHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_DOCUMENT_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
MARKUP_COMPATIBILITY_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"

# The input uses Microsoft extension namespaces in each worksheet. Registering
# them before serialization keeps the prefixes named in mc:Ignorable valid.
for _prefix, _namespace in {
    "": SPREADSHEET_NS,
    "r": OFFICE_DOCUMENT_REL_NS,
    "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
    "x14": "http://schemas.microsoft.com/office/spreadsheetml/2009/9/main",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "x14ac": "http://schemas.microsoft.com/office/spreadsheetml/2009/9/ac",
    "xr": "http://schemas.microsoft.com/office/spreadsheetml/2014/revision",
    "xr2": "http://schemas.microsoft.com/office/spreadsheetml/2015/revision2",
    "xr3": "http://schemas.microsoft.com/office/spreadsheetml/2016/revision3",
}.items():
    ET.register_namespace(_prefix, _namespace)


def sheet_tag(name: str) -> str:
    """Return a qualified SpreadsheetML worksheet tag."""
    return f"{{{SPREADSHEET_NS}}}{name}"


@dataclass(frozen=True)
class CellPatch:
    """One new inline-string cell added to a copied workbook package."""

    row: int
    column: int
    value: str
    # Existing source column whose raw OOXML style is reused.
    style_source_column: int


@dataclass(frozen=True)
class WorksheetPatch:
    """The two added columns and their values for one decision worksheet."""

    title: str
    status_column: int
    details_column: int
    cells: tuple[CellPatch, ...]


def decision_rows(worksheet) -> tuple[dict[str, int | None], tuple[int, ...]]:
    """Resolve each input layout and return only rows that contain a reference.

    The Stickers sheet has formatting through Excel's final row. Inspecting its
    instantiated first-column cells avoids iterating over one million styled blanks.
    """
    headers = [text(worksheet.cell(2, column).value) for column in range(1, worksheet.max_column + 1)]
    indexes = {
        "reference": find_header_index(headers, "REFERENCE"),
        "raw_reference": find_header_index(headers, "REFBRUT", "RAWREFERENCE", "RAWMATERIALREFERENCE"),
        "ecn": find_header_index(headers, "NOECN", "NECN", "ECNNO"),
        "project": find_header_index(headers, "PROJET", "PROJECT"),
        "description": find_header_index(headers, "DESIGNATION", "DESCRIPTION"),
    }
    if indexes["reference"] is None:
        raise ValueError(f"{worksheet.title}: no Référence/Reference header found on row 2.")

    reference_column = indexes["reference"] + 1
    rows = sorted(
        row
        for (row, column), cell in worksheet._cells.items()
        if row >= 3 and column == reference_column and text(cell.value)
    )
    return indexes, tuple(rows)


def rightmost_populated_column(worksheet, row: int) -> int:
    """Return an existing populated cell to use as a style source."""
    for column in range(worksheet.max_column, 0, -1):
        if text(worksheet.cell(row, column).value):
            return column
    return 1


def make_worksheet_patch(
    worksheet,
    *,
    bom_by_reference: dict[str, tuple[BomEntry, ...]],
    bom_by_ecn: dict[str, tuple[BomEntry, ...]],
    bom_by_family: dict[str, tuple[BomEntry, ...]],
    json_by_reference: dict[str, tuple[JsonMaterialEntry, ...]],
    description_entries: tuple[BomEntry, ...],
) -> tuple[WorksheetPatch, Counter[str]]:
    """Build annotations while leaving the source workbook cells unmodified."""
    indexes, rows = decision_rows(worksheet)
    status_column = worksheet.max_column + 1
    details_column = status_column + 1
    group_source_column = rightmost_populated_column(worksheet, 1)
    header_source_column = rightmost_populated_column(worksheet, 2)
    cells = [
        CellPatch(1, status_column, "System comparison", group_source_column),
        CellPatch(2, status_column, "Match status", header_source_column),
        CellPatch(2, details_column, "Matched system data", header_source_column),
    ]
    counts: Counter[str] = Counter()

    for row in rows:
        reference = text(worksheet.cell(row, indexes["reference"] + 1).value)
        raw_reference = (
            text(worksheet.cell(row, indexes["raw_reference"] + 1).value)
            if indexes["raw_reference"] is not None
            else ""
        )
        requested_ecn = (
            normalized_ecn(worksheet.cell(row, indexes["ecn"] + 1).value)
            if indexes["ecn"] is not None
            else None
        )
        project = (
            text(worksheet.cell(row, indexes["project"] + 1).value)
            if indexes["project"] is not None
            else ""
        )
        description = (
            text(worksheet.cell(row, indexes["description"] + 1).value)
            if indexes["description"] is not None
            else ""
        )
        status, details = system_match(
            reference=reference,
            raw_reference=raw_reference,
            requested_ecn=requested_ecn,
            project=project,
            description=description,
            bom_by_reference=bom_by_reference,
            bom_by_ecn=bom_by_ecn,
            bom_by_family=bom_by_family,
            json_by_reference=json_by_reference,
            description_entries=description_entries,
        )
        counts[status] += 1
        data_style_source_column = (
            indexes["description"] if indexes["description"] is not None else indexes["reference"]
        ) + 1
        cells.extend(
            (
                CellPatch(row, status_column, status, data_style_source_column),
                CellPatch(row, details_column, details, data_style_source_column),
            )
        )
    return WorksheetPatch(worksheet.title, status_column, details_column, tuple(cells)), counts


def cell_column(cell_reference: str) -> int:
    """Return the numeric column of an A1 cell reference."""
    match = re.fullmatch(r"([A-Z]+)\d+", cell_reference)
    if not match:
        raise ValueError(f"Unsupported worksheet cell reference: {cell_reference}")
    value = 0
    for character in match.group(1):
        value = value * 26 + ord(character) - ord("A") + 1
    return value


def update_range_end_column(reference: str, final_column: int) -> str:
    """Extend the end column of an A1 range while preserving its row bounds."""
    match = re.fullmatch(r"(\$?[A-Z]+\$?\d+):(\$?)[A-Z]+(\$?\d+)", reference)
    if not match:
        return reference
    return f"{match.group(1)}:{match.group(2)}{get_column_letter(final_column)}{match.group(3)}"


def row_element(sheet_data: ET.Element, row_number: int) -> ET.Element:
    """Find or insert a row in ascending order without disturbing other XML nodes."""
    for row in sheet_data.findall(sheet_tag("row")):
        if int(row.attrib["r"]) == row_number:
            return row
    row = ET.Element(sheet_tag("row"), {"r": str(row_number)})
    insertion = len(sheet_data)
    for index, existing in enumerate(sheet_data):
        if existing.tag == sheet_tag("row") and int(existing.attrib["r"]) > row_number:
            insertion = index
            break
    sheet_data.insert(insertion, row)
    return row


def source_styles(root: ET.Element) -> dict[tuple[int, int], int]:
    """Read original cell style IDs directly from worksheet XML.

    ``openpyxl`` can materialize transient style IDs for copied Excel styles;
    reading the source XML avoids writing an ID not present in styles.xml.
    """
    styles: dict[tuple[int, int], int] = {}
    sheet_data = root.find(sheet_tag("sheetData"))
    if sheet_data is None:
        return styles
    for row in sheet_data.findall(sheet_tag("row")):
        row_number = int(row.attrib["r"])
        for cell in row.findall(sheet_tag("c")):
            styles[(row_number, cell_column(cell.attrib["r"]))] = int(cell.attrib.get("s", "0"))
    return styles


def set_inline_string(row: ET.Element, patch: CellPatch, final_column: int, style_id: int) -> None:
    """Insert or replace an inline-string cell while retaining worksheet row order."""
    reference = f"{get_column_letter(patch.column)}{patch.row}"
    cell = next(
        (candidate for candidate in row.findall(sheet_tag("c")) if candidate.attrib.get("r") == reference),
        None,
    )
    if cell is None:
        cell = ET.Element(sheet_tag("c"), {"r": reference})
        insertion = 0
        last_cell = -1
        for index, candidate in enumerate(row):
            if candidate.tag != sheet_tag("c"):
                continue
            last_cell = index
            if cell_column(candidate.attrib["r"]) > patch.column:
                insertion = index
                break
        else:
            insertion = last_cell + 1
        row.insert(insertion, cell)
    else:
        for child in list(cell):
            cell.remove(child)

    cell.attrib.clear()
    cell.attrib.update({"r": reference, "s": str(style_id), "t": "inlineStr"})
    inline = ET.SubElement(cell, sheet_tag("is"))
    value = ET.SubElement(inline, sheet_tag("t"))
    value.text = patch.value
    if patch.value[:1].isspace() or patch.value[-1:].isspace():
        value.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    row.set("spans", f"1:{final_column}")


def normalize_ignorable_namespaces(root: ET.Element) -> None:
    """Remove mc:Ignorable prefixes not emitted in the rewritten worksheet XML.

    ElementTree correctly preserves namespaced elements and attributes, but it
    intentionally omits unused namespace declarations. Excel rejects a worksheet
    when its ``mc:Ignorable`` attribute still names one of those omitted prefixes.
    """
    attribute = f"{{{MARKUP_COMPATIBILITY_NS}}}Ignorable"
    declared_prefixes = {
        "x14ac": "http://schemas.microsoft.com/office/spreadsheetml/2009/9/ac",
        "xr": "http://schemas.microsoft.com/office/spreadsheetml/2014/revision",
        "xr2": "http://schemas.microsoft.com/office/spreadsheetml/2015/revision2",
        "xr3": "http://schemas.microsoft.com/office/spreadsheetml/2016/revision3",
        "x14": "http://schemas.microsoft.com/office/spreadsheetml/2009/9/main",
    }
    used_namespaces = {
        value[1:].split("}", 1)[0]
        for element in root.iter()
        for value in (element.tag, *element.attrib)
        if value.startswith("{")
    }
    prefixes = root.get(attribute, "").split()
    retained = [
        prefix
        for prefix in prefixes
        if declared_prefixes.get(prefix) in used_namespaces
    ]
    if retained:
        root.set(attribute, " ".join(retained))
    else:
        root.attrib.pop(attribute, None)


def patch_worksheet_xml(content: bytes, patch: WorksheetPatch) -> bytes:
    """Append the comparison columns to one worksheet XML part only.

    The OOXML package is otherwise copied byte-for-byte, preserving source
    comments, threaded comments, connections, labels, custom XML, and printer
    settings that openpyxl does not round-trip.
    """
    root = ET.fromstring(content)
    final_column = patch.details_column
    dimension = root.find(sheet_tag("dimension"))
    if dimension is not None and dimension.get("ref"):
        dimension.set("ref", update_range_end_column(dimension.attrib["ref"], final_column))
    auto_filter = root.find(sheet_tag("autoFilter"))
    if auto_filter is not None and auto_filter.get("ref"):
        auto_filter.set("ref", update_range_end_column(auto_filter.attrib["ref"], final_column))

    styles = source_styles(root)
    sheet_data = root.find(sheet_tag("sheetData"))
    if sheet_data is None:
        raise ValueError(f"{patch.title}: worksheet has no sheetData element.")
    for cell_patch in patch.cells:
        style_id = styles.get((cell_patch.row, cell_patch.style_source_column), 0)
        set_inline_string(
            row_element(sheet_data, cell_patch.row),
            cell_patch,
            final_column,
            style_id,
        )

    columns = root.find(sheet_tag("cols"))
    if columns is None:
        columns = ET.Element(sheet_tag("cols"))
        root.insert(list(root).index(sheet_data), columns)
    columns.extend(
        (
            ET.Element(
                sheet_tag("col"),
                {"min": str(patch.status_column), "max": str(patch.status_column), "width": "38", "customWidth": "1"},
            ),
            ET.Element(
                sheet_tag("col"),
                {"min": str(patch.details_column), "max": str(patch.details_column), "width": "115", "customWidth": "1"},
            ),
        )
    )

    merge_cells = root.find(sheet_tag("mergeCells"))
    merge_ref = f"{get_column_letter(patch.status_column)}1:{get_column_letter(patch.details_column)}1"
    if merge_cells is None:
        merge_cells = ET.Element(sheet_tag("mergeCells"), {"count": "0"})
        root.insert(list(root).index(sheet_data) + 1, merge_cells)
    if not any(cell.attrib.get("ref") == merge_ref for cell in merge_cells.findall(sheet_tag("mergeCell"))):
        ET.SubElement(merge_cells, sheet_tag("mergeCell"), {"ref": merge_ref})
        merge_cells.set("count", str(len(merge_cells.findall(sheet_tag("mergeCell")))))

    normalize_ignorable_namespaces(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def worksheet_parts_by_title(package: zipfile.ZipFile) -> dict[str, str]:
    """Resolve worksheet titles to their OOXML package part paths."""
    workbook = ET.fromstring(package.read("xl/workbook.xml"))
    relationships = ET.fromstring(package.read("xl/_rels/workbook.xml.rels"))
    targets = {
        relationship.attrib["Id"]: relationship.attrib["Target"]
        for relationship in relationships.findall(f"{{{PACKAGE_REL_NS}}}Relationship")
    }
    parts: dict[str, str] = {}
    sheets = workbook.find(sheet_tag("sheets"))
    if sheets is None:
        raise ValueError("Workbook has no sheets collection.")
    for sheet in sheets.findall(sheet_tag("sheet")):
        title = sheet.attrib["name"]
        relationship_id = sheet.attrib[f"{{{OFFICE_DOCUMENT_REL_NS}}}id"]
        target = targets[relationship_id]
        part = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
        parts[title] = part
    return parts


def write_preserving_package(
    source_path: Path,
    output_path: Path,
    patches: Iterable[WorksheetPatch],
) -> None:
    """Copy an XLSX package and replace only the four amended worksheet XML parts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=".xlsx", dir=output_path.parent
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        with zipfile.ZipFile(source_path, "r") as source:
            parts = worksheet_parts_by_title(source)
            replacements = {
                parts[patch.title]: patch_worksheet_xml(source.read(parts[patch.title]), patch)
                for patch in patches
            }
            with zipfile.ZipFile(temporary_path, "w") as target:
                for item in source.infolist():
                    target.writestr(item, replacements.get(item.filename, source.read(item.filename)))
        os.replace(temporary_path, output_path)
        os.chmod(output_path, source_path.stat().st_mode)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def annotate_workbook(
    decision_path: Path,
    ecn_path: Path,
    bom_path: Path,
    output_path: Path,
) -> Counter[str]:
    """Create the annotated output workbook and return the status counts."""
    records = json.loads(ecn_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{ecn_path} must contain a JSON array of ECN records.")
    json_by_reference = json_material_index(record for record in records if isinstance(record, dict))
    bom_by_reference, bom_by_ecn, bom_by_family, description_entries = load_bom_index(bom_path)

    workbook = load_workbook(decision_path, read_only=False, data_only=False)
    try:
        results = [
            make_worksheet_patch(
                worksheet,
                bom_by_reference=bom_by_reference,
                bom_by_ecn=bom_by_ecn,
                bom_by_family=bom_by_family,
                json_by_reference=json_by_reference,
                description_entries=description_entries,
            )
            for worksheet in workbook.worksheets
        ]
    finally:
        workbook.close()

    patches, counters = zip(*results, strict=True)
    counts: Counter[str] = Counter()
    for counter in counters:
        counts.update(counter)
    write_preserving_package(decision_path, output_path, patches)
    return counts


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-workbook", type=Path, default=DEFAULT_DECISION_WORKBOOK)
    parser.add_argument("--ecn-export", type=Path, default=DEFAULT_ECN_EXPORT)
    parser.add_argument("--bom-workbook", type=Path, default=DEFAULT_BOM_WORKBOOK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    for source in (args.decision_workbook, args.ecn_export, args.bom_workbook):
        if not source.is_file():
            raise FileNotFoundError(f"Required source does not exist: {source}")
    counts = annotate_workbook(
        args.decision_workbook,
        args.ecn_export,
        args.bom_workbook,
        args.output,
    )
    print(f"Created {args.output}")
    print("Annotated decision rows:", sum(counts.values()))
    for status, count in sorted(counts.items()):
        print(f"  {count:>3}  {status}")


if __name__ == "__main__":
    main()
