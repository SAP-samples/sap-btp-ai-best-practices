"""Load the private anonymization configuration.

The configuration is a YAML file kept OUTSIDE version control (by default
``data/anonymization/terms.yaml``; ``data/`` is git-ignored). It holds every
original customer term, code pattern and the secret key. This module only
knows the shape of that file; it contains no customer data itself.

See ``scripts/anonymization/terms.example.yaml`` for a documented example.

Example:
    >>> from scripts.anonymization.config import load_config
    >>> config = load_config("data/anonymization/terms.yaml")   # doctest: +SKIP
    >>> config.literals[0].source                               # doctest: +SKIP
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LiteralRule:
    """Replace one literal string.

    Attributes:
        source: Original text to find.
        target: Replacement text.
        ignore_case: Match regardless of case (the target is used as written).
        boundary: ``"none"`` matches anywhere, ``"alnum"`` only when the
            characters around the match are not letters or digits (so
            ``_`` and ``-`` still count as separators).
    """

    source: str
    target: str
    ignore_case: bool = False
    boundary: str = "none"


@dataclass(frozen=True)
class DigitRule:
    """Permute the digits captured by a regular expression.

    Attributes:
        name: Domain name of the permutation (keeps mappings independent).
        pattern: Regex with a named group ``digits``; optional groups
            ``prefix`` and ``letter`` are rewritten through the maps below.
        ignore_case: Compile the pattern case-insensitively.
        prefix_map: Upper-case original prefix to replacement prefix.
        letter_map: Upper-case original letter to replacement letter.
        skip_digits: Digit values left untouched (placeholders).
    """

    name: str
    pattern: str
    ignore_case: bool = False
    prefix_map: dict[str, str] = field(default_factory=dict)
    letter_map: dict[str, str] = field(default_factory=dict)
    skip_digits: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelFamilyConfig:
    """Rename model-family codes found in the data (e.g. ``A123`` in ``A123V``).

    Attributes:
        harvest_pattern: Regex whose group 1 is a family code; it is run over
            the configured harvest sources to collect every family code.
        fixed: Family codes with a chosen replacement.
        generated_prefix: Prefix for the remaining codes, numbered in sorted
            order (``prefix`` + two digits).
    """

    harvest_pattern: str = ""
    fixed: dict[str, str] = field(default_factory=dict)
    generated_prefix: str = ""


@dataclass(frozen=True)
class HarvestConfig:
    """Where to collect values that need a generated replacement.

    Attributes:
        person_fields: JSON keys whose values are person names.
        keep_people: Account names that are not persons (left as they are).
        extra_people: Person names that only occur in file names or text.
        private_email_domains: Domains whose e-mail local parts are replaced.
        supplier_columns: ``{workbook glob: column header}`` with supplier names.
        number_columns: ``{workbook glob: [column headers]}`` holding plain
            numeric material numbers.
        number_length: Length of the plain numeric material numbers.
    """

    person_fields: tuple[str, ...] = ()
    keep_people: tuple[str, ...] = ()
    extra_people: tuple[str, ...] = ()
    private_email_domains: tuple[str, ...] = ()
    supplier_columns: dict[str, str] = field(default_factory=dict)
    number_columns: dict[str, list[str]] = field(default_factory=dict)
    number_length: int = 8


@dataclass(frozen=True)
class DatasetConfig:
    """Which source files to anonymize and how.

    Attributes:
        source_root: Folder holding the original data (``data``).
        output_root: Folder receiving the anonymized mirror.
        workbooks: Workbook paths relative to ``source_root``.
        json_exports: ``{relative path: [ECN numbers to keep]}``; an empty
            list keeps every record.
        json_number_key: Key holding the record number in the JSON export.
        pdfs: PDF paths (relative to the repository root) rewritten in place.
        clear_columns: Header names (first row of a sheet) whose data cells are
            emptied in every workbook. Used for derived helper columns that
            glue several original codes together (for example ``Concat``), where
            the boundary-based text rules cannot see the embedded codes.
    """

    source_root: str = "data"
    output_root: str = "data/anonymized"
    workbooks: tuple[str, ...] = ()
    json_exports: dict[str, list[str]] = field(default_factory=dict)
    json_number_key: str = "Number"
    pdfs: tuple[str, ...] = ()
    clear_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepositoryConfig:
    """Which repository files are rewritten.

    Attributes:
        include: Paths (folders or files) relative to the repository root.
        exclude: Glob patterns of paths never touched.
        filename_literals: Extra rules applied only to file and folder names
            (e.g. a lower-case plant name that must become ``plant-a``).
    """

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    filename_literals: tuple[LiteralRule, ...] = ()


@dataclass(frozen=True)
class AnonymizationConfig:
    """The whole private configuration.

    Attributes:
        path: File the configuration was read from.
        secret_key: Key for the digit permutations.
        literals: Ordered literal rules (applied first to last).
        codes: Short codes replaced only between non-alphanumeric characters.
        model_families: Model-family renaming settings.
        digit_rules: Ordered digit-permutation rules.
        harvest: Harvest settings.
        datasets: Dataset settings.
        repository: Repository rewrite settings.
        scan_terms: Extra original terms the leak scan must not find.
        scan_allow: Exact matches the leak scan ignores (false positives).
    """

    path: Path
    secret_key: str
    literals: tuple[LiteralRule, ...]
    codes: tuple[LiteralRule, ...]
    model_families: ModelFamilyConfig
    digit_rules: tuple[DigitRule, ...]
    harvest: HarvestConfig
    datasets: DatasetConfig
    repository: RepositoryConfig
    scan_terms: tuple[str, ...]
    scan_allow: tuple[str, ...]

    @property
    def work_dir(self) -> Path:
        """Folder of the configuration; also holds ``mapping.json``."""
        return self.path.parent


def _literal(raw: dict[str, Any], default_boundary: str = "none") -> LiteralRule:
    """Build a ``LiteralRule`` from one YAML mapping."""
    boundary = raw.get("boundary", default_boundary)
    if boundary not in {"none", "alnum"}:
        raise ValueError(f"unknown boundary {boundary!r} in {raw!r}")
    return LiteralRule(
        source=str(raw["from"]),
        target=str(raw["to"]),
        ignore_case=bool(raw.get("ignore_case", False)),
        boundary=boundary,
    )


def _digit_rule(raw: dict[str, Any]) -> DigitRule:
    """Build a ``DigitRule`` and check its pattern compiles with a ``digits`` group."""
    rule = DigitRule(
        name=str(raw["name"]),
        pattern=str(raw["pattern"]),
        ignore_case=bool(raw.get("ignore_case", False)),
        prefix_map={str(k).upper(): str(v) for k, v in (raw.get("prefix_map") or {}).items()},
        letter_map={str(k).upper(): str(v) for k, v in (raw.get("letter_map") or {}).items()},
        skip_digits=tuple(str(v) for v in raw.get("skip_digits") or ()),
    )
    if "digits" not in re.compile(rule.pattern).groupindex:
        raise ValueError(f"digit rule {rule.name!r} needs a named group 'digits'")
    return rule


def load_config(path: str | Path) -> AnonymizationConfig:
    """Read and validate the private YAML configuration.

    Args:
        path: Path to the YAML file.

    Returns:
        A frozen ``AnonymizationConfig``.

    Raises:
        FileNotFoundError: When the file does not exist.
        ValueError: When a rule is malformed.
    """
    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not raw.get("secret_key"):
        raise ValueError("secret_key is required (generate one with: python -c 'import secrets;print(secrets.token_hex(32))')")
    families = raw.get("model_families") or {}
    harvest = raw.get("harvest") or {}
    datasets = raw.get("datasets") or {}
    repository = raw.get("repository") or {}
    return AnonymizationConfig(
        path=config_path,
        secret_key=str(raw["secret_key"]),
        literals=tuple(_literal(item) for item in raw.get("literals") or ()),
        codes=tuple(_literal(item, default_boundary="alnum") for item in raw.get("codes") or ()),
        model_families=ModelFamilyConfig(
            harvest_pattern=str(families.get("harvest_pattern", "")),
            fixed={str(k).upper(): str(v) for k, v in (families.get("fixed") or {}).items()},
            generated_prefix=str(families.get("generated_prefix", "")),
        ),
        digit_rules=tuple(_digit_rule(item) for item in raw.get("digit_rules") or ()),
        harvest=HarvestConfig(
            person_fields=tuple(harvest.get("person_fields") or ()),
            keep_people=tuple(harvest.get("keep_people") or ()),
            extra_people=tuple(harvest.get("extra_people") or ()),
            private_email_domains=tuple(d.lower() for d in harvest.get("private_email_domains") or ()),
            supplier_columns=dict(harvest.get("supplier_columns") or {}),
            number_columns={k: list(v) for k, v in (harvest.get("number_columns") or {}).items()},
            number_length=int(harvest.get("number_length", 8)),
        ),
        datasets=DatasetConfig(
            source_root=str(datasets.get("source_root", "data")),
            output_root=str(datasets.get("output_root", "data/anonymized")),
            workbooks=tuple(datasets.get("workbooks") or ()),
            json_exports={k: list(v or []) for k, v in (datasets.get("json_exports") or {}).items()},
            json_number_key=str(datasets.get("json_number_key", "Number")),
            pdfs=tuple(datasets.get("pdfs") or ()),
            clear_columns=tuple(str(c).strip() for c in datasets.get("clear_columns") or ()),
        ),
        repository=RepositoryConfig(
            include=tuple(repository.get("include") or ()),
            exclude=tuple(repository.get("exclude") or ()),
            filename_literals=tuple(_literal(item) for item in repository.get("filename_literals") or ()),
        ),
        scan_terms=tuple(str(t) for t in raw.get("scan_terms") or ()),
        scan_allow=tuple(str(t) for t in raw.get("scan_allow") or ()),
    )
