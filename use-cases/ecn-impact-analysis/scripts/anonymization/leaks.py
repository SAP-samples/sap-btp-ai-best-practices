"""Scan published folders for original terms that survived anonymization.

The scan reads text files, workbook cells (and sheet titles), JSON files and
PDF text, and reports every occurrence of:

* each configured ``scan_terms`` entry (plain text, case-insensitive; entries
  starting with ``re:`` are regular expressions),
* the source side of every literal and code rule,
* harvested people (all name variants), suppliers and model-family codes,
* harvested numeric material numbers.

Matches listed in ``scan_allow`` are ignored. Findings contain original text,
so the report is written to the private work folder.

Example:
    >>> findings = scan_paths([Path("api"), Path("data/anonymized")], terms)   # doctest: +SKIP
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
import openpyxl

from .config import AnonymizationConfig
from .mapping import MappingStore
from .replacer import person_variants

_SKIP_DIRS = {".git", "node_modules", "dist", "dist-e2e", ".venv", "__pycache__", "test-results", "test-output"}


@dataclass(frozen=True)
class Finding:
    """One surviving original term.

    Attributes:
        path: File where it was found.
        location: Line number, ``sheet!cell`` or ``page N``.
        term: The scan term (or pattern) that matched.
        excerpt: Surrounding text.
    """

    path: Path
    location: str
    term: str
    excerpt: str


def _literal_alternation(values: Iterable[str]) -> str:
    """Regex alternation of literals, longest first."""
    return "|".join(re.escape(v) for v in sorted({v for v in values if v}, key=lambda v: (-len(v), v)))


def build_scan_patterns(config: AnonymizationConfig, store: MappingStore, numbers: Iterable[str]) -> list[tuple[str, re.Pattern[str]]]:
    """Compile every term the published files must not contain.

    Returns:
        ``(label, compiled pattern)`` pairs.
    """
    patterns: list[tuple[str, re.Pattern[str]]] = []

    def plain(term: str, boundary: bool = False) -> None:
        body = re.escape(term)
        if boundary:
            body = r"(?<![A-Za-z0-9])" + body + r"(?![A-Za-z0-9])"
        patterns.append((term, re.compile(body, re.IGNORECASE)))

    for term in config.scan_terms:
        if term.startswith("re:"):
            patterns.append((term, re.compile(term[3:])))
        else:
            plain(term, boundary=len(term) <= 4)
    for rule in config.literals:
        plain(rule.source, boundary=rule.boundary == "alnum" or len(rule.source) <= 4)
    for rule in config.codes:
        patterns.append((rule.source, re.compile(r"(?<![A-Za-z0-9])" + re.escape(rule.source) + r"(?![A-Za-z0-9])")))
    # Large literal sets are grouped into one alternation each (thousands of
    # separate patterns would make the scan very slow); the finding then
    # reports the matched text itself.
    forms = {form for original, fake in store.people.items() for form, _ in person_variants(original, fake)}
    if forms:
        patterns.append(("<person>", re.compile(r"(?<![A-Za-z])(?:" + _literal_alternation(forms) + r")(?![a-z])")))
    if store.suppliers:
        patterns.append(("<supplier>", re.compile(
            r"(?<![A-Za-z0-9])(?:" + _literal_alternation(store.suppliers) + r")(?![A-Za-z0-9])", re.IGNORECASE)))
    if store.families:
        dashed = {f"{code[:2]}-{code[2:]}" for code in store.families}
        patterns.append(("<model family>", re.compile(
            r"(?<![A-Za-z0-9])(?:" + _literal_alternation(set(store.families) | dashed) + r")(?![0-9])",
            re.IGNORECASE)))
    number_set = sorted(set(numbers))
    if number_set:
        # Same left boundary as the replacer: digits glued to letters (change
        # codes such as "M...12345678") are other identifiers, not materials.
        patterns.append(("<material number>",
                         re.compile(r"(?<![0-9A-Za-z])(?:" + "|".join(number_set) + r")(?![0-9])")))
    return patterns


def _iter_files(paths: Iterable[Path]) -> Iterator[Path]:
    """Yield files under the given paths, skipping build and VCS folders."""
    for path in paths:
        if path.is_file():
            yield path
            continue
        for child in sorted(path.rglob("*")):
            # Local secret files (.env) are git-ignored and never published.
            if child.is_file() and not (set(child.parts) & _SKIP_DIRS) and child.name != ".env":
                yield child


def _iter_chunks(path: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(location, text)`` chunks of one file (including its own name)."""
    yield "file name", path.name
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        workbook = openpyxl.load_workbook(path, read_only=True)
        try:
            for sheet in workbook.worksheets:
                yield f"{sheet.title} (sheet title)", sheet.title
                for row_index, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                    for column_index, value in enumerate(row, start=1):
                        if value is not None:
                            yield f"{sheet.title}!R{row_index}C{column_index}", str(value)
        finally:
            workbook.close()
        return
    if suffix == ".pdf":
        with fitz.open(path) as document:
            for number, page in enumerate(document, start=1):
                yield f"page {number}", page.get_text()
            for key, value in (document.metadata or {}).items():
                if value:
                    yield f"metadata {key}", str(value)
        return
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        return
    text = data.decode("utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(), start=1):
        yield f"line {number}", line


def scan_paths(paths: Iterable[Path], patterns: list[tuple[str, re.Pattern[str]]], allow: Iterable[str] = ()) -> list[Finding]:
    """Return every match of ``patterns`` in the files under ``paths``.

    Args:
        paths: Files or folders to scan.
        patterns: Output of ``build_scan_patterns``.
        allow: Exact matched strings to ignore.

    Returns:
        Findings in file order.
    """
    allowed = set(allow)
    findings: list[Finding] = []
    seen: set[str] = set()
    for path in _iter_files(paths):
        for location, text in _iter_chunks(path):
            # Workbook cells repeat a lot: a value checked once is clean everywhere.
            if text in seen:
                continue
            clean = True
            for label, pattern in patterns:
                for match in pattern.finditer(text):
                    if match.group(0) in allowed:
                        continue
                    clean = False
                    term = f"{label} {match.group(0)}" if label.startswith("<") else label
                    start = max(match.start() - 40, 0)
                    findings.append(Finding(path, location, term, text[start:match.end() + 40].replace("\n", " ")))
            if clean and len(text) < 200:
                seen.add(text)
    return findings


def write_report(findings: list[Finding], target: Path) -> None:
    """Write the private leak report (Markdown)."""
    lines = ["# Leak scan", "", f"Findings: {len(findings)}", ""]
    lines += [f"- `{f.path}` {f.location} [{f.term}]: {f.excerpt}" for f in findings]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
