"""Contract of the tables the ETL delivers (``arcf_dp_contract.json``).

The application reads its own copy of the same file, so the two sides cannot disagree about a column. A test
checks that both copies are equal (``tests/unit/test_etl_standalone.py``).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Set, Tuple

CONTRACT_FILE = Path(__file__).resolve().parent / "arcf_dp_contract.json"
ColumnSpec = Tuple[str, str, str, bool]  # name, HANA type, SQLite type, optional


@lru_cache(maxsize=1)
def table_specs() -> Dict[str, List[ColumnSpec]]:
    """Column specs of every table.

    Returns:
        {table: [(column, HANA type, SQLite type, optional)]}.
    """
    tables = json.loads(CONTRACT_FILE.read_text(encoding="utf-8"))["tables"]
    return {name: [(c["name"], c["hana"], c["sqlite"], bool(c["optional"])) for c in spec["columns"]] for name, spec in tables.items()}


def columns_of(table: str) -> List[str]:
    """Column names of a table in contract order; empty for an unknown table."""
    return [name for name, *_ in table_specs().get(table.upper(), [])]


def boolean_columns(table: str) -> Set[str]:
    """Columns of a table that hold yes / no values."""
    return {name for name, hana_type, *_ in table_specs().get(table.upper(), []) if "BOOLEAN" in hana_type.upper()}
