"""Collect the values that need generated replacements from the source data.

Rules in the configuration describe patterns; some replacements, however,
can only be built from the data itself:

* person names (JSON fields such as ``CreatedBy``),
* supplier names (a workbook column),
* plain numeric material numbers (only numbers that really are materials are
  permuted, so quantities, dates and group codes are never touched),
* model-family codes (every code matching the configured pattern).

Example:
    >>> result = harvest(config, records_by_file, workbook_paths)   # doctest: +SKIP
    >>> sorted(result.families)[:2]                                  # doctest: +SKIP
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl

from .config import AnonymizationConfig


@dataclass
class HarvestResult:
    """Values collected from the sources.

    Attributes:
        people: Canonical person names (``"Last, First"`` when it can be derived).
        suppliers: Supplier names.
        numbers: Plain numeric material numbers.
        families: Upper-case model-family codes.
        aliases: Other spellings found in the source, mapped to their
            canonical person (``"Doe , Jane"`` -> ``"Doe, Jane"``).
    """

    people: set[str] = field(default_factory=set)
    suppliers: set[str] = field(default_factory=set)
    numbers: set[str] = field(default_factory=set)
    families: set[str] = field(default_factory=set)
    aliases: dict[str, str] = field(default_factory=dict)


# Decorations PLM systems add around person names.
_DELETED_PREFIX = re.compile(r"^(?:DELETED|INACTIVE)[-_ ]+", re.IGNORECASE)
_TRAILING_NOTE = re.compile(r"\s*\([^)]*\)\s*$")
_GLUED_ROLE = re.compile(r"(?<=[a-zà-ÿ])(Administrator|Admin)$")
# Words that appear in the surname slot of malformed records ("Engineering, Jane Doe").
_ROLE_WORDS = {"engineering", "admin", "administrator", "external", "service", "support", "quality",
               "purchasing", "manufacturing", "design", "team", "user"}
_PARTICLES ={"de", "da", "do", "dos", "das", "del", "van", "von", "der", "den", "la", "le"}
# One capitalised name word ("Jean-Luc", "D'Angelo"), and a name part made of such words.
_NAME_WORD = re.compile(r"[A-ZÀ-Þ][A-Za-zÀ-ÿ'&#;.-]*")
_NAME_PART = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'&#;. -]*")
_TRAILING_TOKEN =re.compile(r"\s+(?:\S*[_0-9]\S*|Admin|Administrator)$")
_GLUED_SURNAME_ROLE = re.compile(r"(?<=[a-zà-ÿ])_?(?:Administrator|Admin)(?=\s*,)")


def normalize_person(value: str) -> str | None:
    """Return the canonical ``"Last, First"`` form of a person value, or ``None``.

    Group and technical accounts (underscores, no lower-case letters, a single
    token) are not persons and return ``None``.

    Examples:
        ``"Doe , Jane"`` -> ``"Doe, Jane"``; ``"DELETED-Doe, Jane"`` -> ``"Doe, Jane"``;
        ``"Jane Doe (Admin)"`` -> ``"Doe, Jane"``; ``"Jane DoeAdministrator"`` -> ``"Doe, Jane"``.
    """
    text = _DELETED_PREFIX.sub("", value.strip())
    text = re.sub(r"\b(?:Adm|Admin)_(?=[A-ZÀ-Þ])", "", text)
    # Trailing notes "(External)" and technical tokens "Admin_02" / "OEM_01".
    while _TRAILING_NOTE.search(text) or _TRAILING_TOKEN.search(text):
        text = _TRAILING_TOKEN.sub("", _TRAILING_NOTE.sub("", text))
    # Roles glued to the surname: "DoeAdministrator, Jane", "Doe_Admin, Jane".
    text = _GLUED_SURNAME_ROLE.sub("", text)
    text = _GLUED_ROLE.sub("", text).strip()
    # "First_Last" and "Adm_First": underscores separate name parts here;
    # real group accounts are rejected by the word checks below.
    text = text.replace("_", " ").strip()
    if not re.search(r"[a-zà-ÿ]", text):
        return None
    if "," in text:
        last, _, first = (part.strip() for part in text.partition(","))
        given = first.split()
        if last.lower() in _ROLE_WORDS and len(given) == 2:
            # "Engineering, Jane Doe": a department/role before a full name.
            last, first = given[1], given[0]
        if _NAME_PART.fullmatch(last) and _NAME_PART.fullmatch(first):
            return f"{last}, {first}"
        return None
    tokens = text.split()
    # "First [Middle ...] [de|da|van|von ...] Last" (also upper case).
    words = [t for t in tokens if t.lower() not in _PARTICLES]
    if 2 <= len(tokens) <= 7 and len(words) >= 2 and all(_NAME_WORD.fullmatch(t) for t in words):
        return f"{tokens[-1]}, {' '.join(tokens[:-1])}"
    return None


def iter_json_strings(node: Any) -> Iterator[tuple[str | None, str]]:
    """Yield ``(key, value)`` for every string value (and every key) in a JSON tree.

    Keys are yielded as ``(None, key)`` so pattern harvests also see them.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            yield None, key
            if isinstance(value, str):
                yield key, value
            else:
                yield from iter_json_strings(value)
    elif isinstance(node, list):
        for value in node:
            if isinstance(value, str):
                yield None, value
            else:
                yield from iter_json_strings(value)


def iter_workbook_rows(path: Path) -> Iterator[tuple[str, list[str], tuple[Any, ...]]]:
    """Yield ``(sheet title, header, row values)`` for every data row of a workbook.

    The first row of each sheet is treated as the header.
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook.worksheets:
            header: list[str] | None = None
            for row in sheet.iter_rows(values_only=True):
                if header is None:
                    header = [str(cell).strip() if cell is not None else "" for cell in row]
                    continue
                yield sheet.title, header, row
    finally:
        workbook.close()


def _matches(path: Path, glob: str) -> bool:
    """True when the file name of ``path`` matches the configured glob."""
    return fnmatch.fnmatch(path.name, glob)


def _split_people(value: str) -> Iterable[str]:
    """Split a person field that may hold several names separated by ``;``."""
    for part in value.split(";"):
        part = part.strip()
        if part:
            yield part


def harvest(
    config: AnonymizationConfig,
    json_records: dict[str, list[Any]],
    workbook_paths: Iterable[Path],
) -> HarvestResult:
    """Collect people, suppliers, numbers and families from the selected sources.

    Args:
        config: The private configuration.
        json_records: ``{relative path: kept records}`` of every JSON export
            (already reduced to the published subset).
        workbook_paths: Source workbooks.

    Returns:
        A ``HarvestResult``.
    """
    settings = config.harvest
    result = HarvestResult()
    family_pattern = re.compile(config.model_families.harvest_pattern) if config.model_families.harvest_pattern else None
    keep_people = set(settings.keep_people)
    person_fields = set(settings.person_fields)

    def scan_families(text: str) -> None:
        if family_pattern is not None:
            result.families.update(match.group(1).upper() for match in family_pattern.finditer(text))

    initials: set[str] = set()
    for records in json_records.values():
        for key, value in iter_json_strings(records):
            scan_families(value)
            if key not in person_fields:
                continue
            for raw in _split_people(value):
                if raw in keep_people:
                    continue
                canonical = normalize_person(raw)
                login = _DELETED_PREFIX.sub("", raw)
                if canonical is None and re.fullmatch(r"[a-z][a-z0-9.]{4,}", login):
                    # A bare user login ("jdoe"): replaced like a person name.
                    result.people.add(login)
                    continue
                if canonical is None:
                    # Initials form such as "J.DOE": resolved against surnames below.
                    if re.fullmatch(r"[A-Z]\.[A-Z][A-Z'-]+", raw):
                        initials.add(raw)
                    continue
                result.people.add(canonical)
                if raw != canonical:
                    result.aliases[raw] = canonical

    result.people.update(settings.extra_people)

    for path in workbook_paths:
        supplier_columns = [col for glob, col in settings.supplier_columns.items() if _matches(path, glob)]
        number_columns = [c for glob, cols in settings.number_columns.items() if _matches(path, glob) for c in cols]
        for _sheet, header, row in iter_workbook_rows(path):
            for index, cell in enumerate(row):
                if cell is None:
                    continue
                text = str(cell).strip()
                column = header[index] if index < len(header) else ""
                scan_families(text)
                if column in supplier_columns and text:
                    result.suppliers.add(text)
                if column in number_columns and text.isdigit() and len(text) == settings.number_length:
                    result.numbers.add(text)
    # Initials ("J.DOE") belong to the person with that surname and initial;
    # unknown ones become their own person.
    by_surname: dict[str, list[str]] = {}
    for person in result.people:
        if ", " in person:
            by_surname.setdefault(person.partition(", ")[0].lower(), []).append(person)
    for raw in sorted(initials):
        initial, _, surname = raw.partition(".")
        candidates = [p for p in by_surname.get(surname.lower(), []) if p.partition(", ")[2][:1].upper() == initial]
        if candidates:
            result.aliases[raw] = sorted(candidates)[0]
        else:
            result.people.add(raw)
    return result
