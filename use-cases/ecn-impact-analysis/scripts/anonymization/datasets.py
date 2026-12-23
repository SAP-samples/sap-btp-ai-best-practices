"""Write anonymized copies of workbooks, JSON exports and PDF drawings.

Every writer keeps the structure of its input (sheets, header rows, row and
column counts, JSON shape, PDF page layout) and only passes text through the
shared ``TextAnonymizer``. Numeric cells are rewritten only when they are a
harvested material number, so quantities, dates and measures keep their
values.

Example:
    >>> anonymize_workbook(src, dst, anonymizer, numbers)   # doctest: +SKIP
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import openpyxl

from .replacer import TextAnonymizer


@dataclass
class FileReport:
    """What changed in one written file.

    Attributes:
        source: Original file.
        target: Written file.
        items: Rows (workbooks), records (JSON) or pages (PDF) written.
        changed: Cells, strings or text spans that changed.
    """

    source: Path
    target: Path
    items: int
    changed: int


def clear_header_columns(workbook: openpyxl.Workbook, headers: frozenset[str]) -> int:
    """Empty the data cells of every column whose first-row header is in ``headers``.

    The header cell itself is kept, so the sheet keeps its column layout.
    Header names are compared after stripping surrounding spaces.

    Args:
        workbook: Loaded (writable) openpyxl workbook, changed in place.
        headers: Header names of the columns to clear.

    Returns:
        Number of non-empty cells that were cleared.
    """
    if not headers:
        return 0
    cleared = 0
    for sheet in workbook.worksheets:
        first_row = next(sheet.iter_rows(min_row=1, max_row=1), ())
        columns = [cell.column for cell in first_row
                   if isinstance(cell.value, str) and cell.value.strip() in headers]
        for column in columns:
            for (cell,) in sheet.iter_rows(min_row=2, min_col=column, max_col=column):
                if cell.value is not None:
                    cell.value = None
                    cleared += 1
    return cleared


def anonymize_workbook(
    source: Path,
    target: Path,
    anonymizer: TextAnonymizer,
    numbers: frozenset[str],
    on_row: Callable[[], None] | None = None,
    clear_headers: frozenset[str] = frozenset(),
) -> FileReport:
    """Rewrite every text cell, sheet title and numeric material number of a workbook.

    Args:
        source: Original ``.xlsx``.
        target: Output path (parent folders are created).
        anonymizer: The shared text engine.
        numbers: Harvested numeric material numbers (int cells holding one
            of them are permuted as well).
        on_row: Optional progress callback called once per row.
        clear_headers: Header names whose data cells are emptied before the
            text rules run (see ``clear_header_columns``).

    Returns:
        A ``FileReport`` (``items`` = rows across all sheets; ``changed``
        includes the cleared cells).
    """
    workbook = openpyxl.load_workbook(source)
    rows = 0
    changed = clear_header_columns(workbook, clear_headers)
    for sheet in workbook.worksheets:
        new_title = anonymizer.apply(sheet.title)
        if new_title != sheet.title:
            sheet.title = new_title[:31]
        for row in sheet.iter_rows():
            rows += 1
            for cell in row:
                value = cell.value
                if isinstance(value, str):
                    new_value = anonymizer.apply(value)
                elif isinstance(value, int) and not isinstance(value, bool) and str(value) in numbers:
                    new_value = int(anonymizer.apply(str(value)))
                else:
                    continue
                if new_value != value:
                    cell.value = new_value
                    changed += 1
            if on_row is not None:
                on_row()
    # Document properties may name the author or the company.
    workbook.properties.creator = None
    workbook.properties.lastModifiedBy = None
    workbook.properties.title = None
    target.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(target)
    return FileReport(source, target, rows, changed)


def workbook_row_count(path: Path) -> int:
    """Total number of rows across sheets (used to size progress bars)."""
    workbook = openpyxl.load_workbook(path, read_only=True)
    try:
        return sum(sheet.max_row or 0 for sheet in workbook.worksheets)
    finally:
        workbook.close()


def select_records(records: list[Any], number_key: str, keep: list[str]) -> list[Any]:
    """Keep only the records whose ``number_key`` is listed (all when ``keep`` is empty).

    Args:
        records: Top-level JSON array of the export.
        number_key: Key holding the record number (``Number``).
        keep: Record numbers to publish.

    Returns:
        The kept records in their original order.

    Raises:
        ValueError: When a requested number is not in the export.
    """
    if not keep:
        return list(records)
    wanted = set(keep)
    kept = [record for record in records if isinstance(record, dict) and record.get(number_key) in wanted]
    missing = wanted - {record.get(number_key) for record in kept}
    if missing:
        raise ValueError(f"records not found in export: {sorted(missing)}")
    return kept


def _anonymize_json(node: Any, anonymizer: TextAnonymizer, counter: list[int]) -> Any:
    """Return a copy of a JSON tree with every key and string value anonymized."""
    if isinstance(node, dict):
        result: dict[str, Any] = {}
        for key, value in node.items():
            new_key = anonymizer.apply(key)
            if new_key != key:
                counter[0] += 1
            result[new_key] = _anonymize_json(value, anonymizer, counter)
        return result
    if isinstance(node, list):
        return [_anonymize_json(value, anonymizer, counter) for value in node]
    if isinstance(node, str):
        new_value = anonymizer.apply(node)
        if new_value != node:
            counter[0] += 1
        return new_value
    return node


def anonymize_json_records(records: list[Any], target: Path, anonymizer: TextAnonymizer, source: Path) -> FileReport:
    """Write an anonymized JSON array.

    Args:
        records: Records already reduced with ``select_records``.
        target: Output path.
        anonymizer: The shared text engine.
        source: Original file (for the report only).

    Returns:
        A ``FileReport`` (``items`` = records written).
    """
    counter = [0]
    payload = _anonymize_json(records, anonymizer, counter)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    return FileReport(source, target, len(records), counter[0])


def anonymize_pdf(source: Path, target: Path, anonymizer: TextAnonymizer) -> FileReport:
    """Rewrite the text spans of a vector PDF in place of the original glyphs.

    Each changed span is redacted (glyphs removed, no fill) and the new text is
    written at the span's baseline with Helvetica at the original size,
    shrunk if it would be wider than the original span. Metadata is cleared.

    Args:
        source: Original PDF.
        target: Output PDF (may equal ``source``; the file is replaced).
        anonymizer: The shared text engine.

    Returns:
        A ``FileReport`` (``items`` = pages, ``changed`` = rewritten spans).
    """
    document = fitz.open(source)
    changed = 0
    for page in document:
        pending: list[tuple[fitz.Point, str, float, tuple[float, float, float], float]] = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    text = span["text"]
                    new_text = anonymizer.apply(text)
                    if new_text == text:
                        continue
                    rect = fitz.Rect(span["bbox"])
                    page.add_redact_annot(rect, fill=False)
                    color_int = span.get("color", 0)
                    color = tuple(((color_int >> shift) & 0xFF) / 255 for shift in (16, 8, 0))
                    pending.append((fitz.Point(span["origin"]), new_text, span["size"], color, rect.width))
                    changed += 1
        if pending:
            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)
            for origin, text, size, color, width in pending:
                font_size = size
                text_width = fitz.get_text_length(text, fontname="helv", fontsize=font_size)
                if width > 0 and text_width > width:
                    font_size = max(size * width / text_width, size * 0.5)
                page.insert_text(origin, text, fontname="helv", fontsize=font_size, color=color)
    document.set_metadata({})
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp.pdf")
    document.save(temporary, garbage=4, deflate=True)
    pages = document.page_count
    document.close()
    temporary.replace(target)
    return FileReport(source, target, pages, changed)
