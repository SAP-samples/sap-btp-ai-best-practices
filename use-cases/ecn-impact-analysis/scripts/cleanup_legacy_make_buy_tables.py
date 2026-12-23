#!/usr/bin/env python3
"""Remove the leftover ``ECN_IMPACT_MAKE_BUY_*`` tables that block ECN deletion.

The make-or-buy feature was removed from this codebase, but its tables can
still exist in a HANA schema with ``RESTRICT`` foreign keys on
``ECN_IMPACT_ECN``.  While they hold rows, deleting the referenced ECNs is
refused with ``ECN_DELETE_EXTERNAL_REFERENCES``.  This script lists and,
only when asked, removes that leftover data.  It never touches a table the
application owns (``PersistenceTableNames``).

Modes
-----
* default (dry run): print each leftover table, its row count and the
  child-first order that would be used.  Nothing is changed.
* ``--apply``: delete every row of the leftover tables, child tables first,
  in one transaction.  Table definitions are kept.
* ``--apply --drop``: delete the rows, then drop the tables, child tables first.

Examples::

    # Show what exists (read-only)
    .venv/bin/python scripts/cleanup_legacy_make_buy_tables.py

    # Delete the rows but keep the tables
    .venv/bin/python scripts/cleanup_legacy_make_buy_tables.py --apply

    # Delete the rows and drop the tables
    .venv/bin/python scripts/cleanup_legacy_make_buy_tables.py --apply --drop

HANA credentials come from the ``hana`` service binding, the same as the API:
on a laptop, write the gitignored ``vcap-local.json`` first with
``.venv/bin/python scripts/setup_local_bindings.py`` (docs/service-bindings.md).
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import text
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))
load_dotenv(ROOT / "api" / ".env")

from app.persistence.codec import normalize_row_keys  # noqa: E402
from app.persistence.hana import create_hana_engine  # noqa: E402
from app.persistence.table_contracts import PersistenceTableNames  # noqa: E402

# Leftover table family; matched in the connected schema only.
LEGACY_PREFIX = "ECN_IMPACT_MAKE_BUY_"
_SAFE_NAME = re.compile(r"^[A-Z0-9_]{1,127}$")


def find_legacy_tables(connection) -> list[str]:
    """Return the leftover table names in ``CURRENT_SCHEMA``.

    Args:
        connection: Open SQLAlchemy connection.

    Returns:
        Sorted table names starting with ``LEGACY_PREFIX``.

    Raises:
        SystemExit: If a name is unsafe to quote or is owned by the application.
    """
    rows = connection.execute(
        text(
            'SELECT "TABLE_NAME" FROM "TABLES" WHERE "SCHEMA_NAME" = CURRENT_SCHEMA '
            'AND "TABLE_NAME" LIKE :pattern ORDER BY "TABLE_NAME"'
        ),
        {"pattern": LEGACY_PREFIX + "%"},
    ).mappings().all()
    names = [str(normalize_row_keys(row)["TABLE_NAME"]) for row in rows]
    owned = {str(value) for value in dataclasses.asdict(PersistenceTableNames()).values()}
    for name in names:
        if not _SAFE_NAME.match(name):
            raise SystemExit(f"Refusing to continue: unexpected table name {name!r}.")
        if name in owned:
            raise SystemExit(f"Refusing to continue: {name} is owned by the application.")
    return names


def child_first_order(connection, tables: list[str]) -> list[str]:
    """Order the leftover tables so every referencing table comes before its parent.

    Foreign keys are read from ``REFERENTIAL_CONSTRAINTS``.  A table outside the
    family that references a family table stops the script, because deleting
    the family would fail on that foreign key.

    Args:
        connection: Open SQLAlchemy connection.
        tables: Leftover table names.

    Returns:
        The same names, children before parents.

    Raises:
        SystemExit: On an outside reference or a foreign-key cycle.
    """
    family = set(tables)
    edges = connection.execute(
        text(
            'SELECT DISTINCT "TABLE_NAME", "REFERENCED_TABLE_NAME" FROM "REFERENTIAL_CONSTRAINTS" '
            'WHERE "SCHEMA_NAME" = CURRENT_SCHEMA AND "REFERENCED_TABLE_NAME" LIKE :pattern'
        ),
        {"pattern": LEGACY_PREFIX + "%"},
    ).mappings().all()
    # children[parent] = tables that reference parent
    children: dict[str, set[str]] = {name: set() for name in tables}
    for edge in (normalize_row_keys(row) for row in edges):
        child, parent = str(edge["TABLE_NAME"]), str(edge["REFERENCED_TABLE_NAME"])
        if child not in family:
            raise SystemExit(
                f"Refusing to continue: {child} references {parent} and is not part of the "
                "leftover family. Review it manually."
            )
        if child != parent and parent in children:
            children[parent].add(child)

    ordered: list[str] = []
    remaining = set(tables)
    while remaining:
        # A table is ready once none of its children are still waiting.
        ready = sorted(name for name in remaining if not (children[name] & remaining))
        if not ready:
            raise SystemExit("Refusing to continue: foreign-key cycle between leftover tables.")
        ordered.extend(ready)
        remaining -= set(ready)
    return ordered


def row_count(connection, table: str) -> int:
    """Return the number of rows in one validated table.

    Args:
        connection: Open SQLAlchemy connection.
        table: Table name already checked against ``_SAFE_NAME``.

    Returns:
        Row count.
    """
    return int(connection.execute(text(f'SELECT COUNT(1) FROM "{table}"')).scalar_one())


def main() -> int:
    """Run the dry run or the requested cleanup.

    Returns:
        Process exit code (``0`` on success).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="delete the leftover rows")
    parser.add_argument("--drop", action="store_true", help="with --apply, also drop the tables")
    args = parser.parse_args()
    if args.drop and not args.apply:
        parser.error("--drop requires --apply")

    engine = create_hana_engine()
    with engine.connect() as connection:
        tables = find_legacy_tables(connection)
        if not tables:
            print(f"No {LEGACY_PREFIX}* tables in the connected schema. Nothing to do.")
            return 0
        ordered = child_first_order(connection, tables)
        counts = {table: row_count(connection, table) for table in ordered}

    print("Leftover tables, in the order they would be cleaned (children first):")
    for table in ordered:
        print(f"  {table}: {counts[table]} rows")
    if not args.apply:
        print("\nDry run only. Re-run with --apply (and optionally --drop) to remove this data.")
        return 0

    # Row deletes share one transaction: either every table is emptied or none is.
    with engine.begin() as connection:
        for table in tqdm(ordered, desc="Deleting rows", unit="table"):
            connection.execute(text(f'DELETE FROM "{table}"'))
    print(f"Deleted {sum(counts.values())} rows from {len(ordered)} tables.")

    if args.drop:
        with engine.begin() as connection:
            for table in tqdm(ordered, desc="Dropping tables", unit="table"):
                connection.execute(text(f'DROP TABLE "{table}"'))
        print(f"Dropped {len(ordered)} tables.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
