"""Validate or import the conditional-rule workbook.

Examples:
    PYTHONPATH=api python scripts/import_conditional_rules.py --file /absolute/path/to/rules.xlsx
    PYTHONPATH=api python scripts/import_conditional_rules.py --file /absolute/path/to/rules.xlsx --validate-only
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.ecn.rules.importer import import_rule_workbook
from app.ecn.rules.models import RuleArtifactMetadata, RuleSourceRow
from app.persistence.artifact_repository import ArtifactRepository
from app.persistence.hana import create_hana_engine
from app.persistence.schema import ensure_schema
from app.persistence.table_contracts import PersistenceTableNames
from tqdm import tqdm


def _arguments() -> argparse.Namespace:
    """Parse the operator-supplied workbook path and validation mode."""
    parser = argparse.ArgumentParser(
        description="Validate and import deterministic conditional rules."
    )
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def _progress(rows: Iterable[RuleSourceRow]) -> Iterable[RuleSourceRow]:
    """Wrap source rows in an operator-visible progress iterator."""
    materialized = tuple(rows)
    return tqdm(
        materialized,
        total=len(materialized),
        unit="rule",
        desc="Parsing rules",
    )


def main() -> int:
    """Validate the source, optionally publish to HANA, and print safe counts."""
    args = _arguments()
    content = args.file.read_bytes()
    metadata = RuleArtifactMetadata(
        artifact_id=str(uuid4()),
        file_name=args.file.name,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        created_at=datetime.now(timezone.utc),
    )
    engine = create_hana_engine()
    try:
        table_names = PersistenceTableNames()
        ensure_schema(engine, table_names)
        repository = ArtifactRepository(engine, table_names)
        result = import_rule_workbook(
            content,
            metadata,
            repository,
            args.validate_only,
            row_progress=_progress,
        )
    finally:
        engine.dispose()
    counts = " ".join(
        f"{state.value}={result.parse_counts[state]}" for state in result.parse_counts
    )
    print(
        f"rows={result.total_rows} {counts} "
        f"validate_only={str(result.validate_only).lower()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
