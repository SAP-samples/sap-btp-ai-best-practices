"""Row filters of the raw extracts, written once and applied by DuckDB (SQL) or by pandas.

A filter is a list of groups. A row passes when every group has at least one condition that is true. A condition is
``(column, "in" | "not in", values)`` and compares the text of the column without surrounding blanks, in capitals;
an empty or missing cell counts as ``""``.

Example: orders of two types::

    (one_of("VBTYP", "C"), one_of("AUART", "ZOR1", "ZOR2"))
"""

from __future__ import annotations

from typing import Dict, Sequence, Set, Tuple

import pandas as pd

Condition = Tuple[str, str, Tuple[str, ...]]
Group = Tuple[Condition, ...]
Where = Sequence[Group]


def one_of(column: str, *values: str) -> Group:
    """Group that is true when the column has one of the values."""
    return ((column.upper(), "in", tuple(v.strip().upper() for v in values)),)


def none_of(column: str, *values: str) -> Group:
    """Group that is true when the column has none of the values."""
    return ((column.upper(), "not in", tuple(v.strip().upper() for v in values)),)


def any_of(*groups: Group) -> Group:
    """Group that is true when one of the groups is true."""
    return tuple(condition for group in groups for condition in group)


def where_columns(where: Where) -> Set[str]:
    """Columns that a filter reads."""
    return {column for group in where for column, _, _ in group}


def where_sql(where: Where, columns: Dict[str, str]) -> str:
    """SQL text of a filter.

    Args:
        where: filter.
        columns: SQL expression of each column.

    Returns:
        Condition for a WHERE clause.

    Raises:
        KeyError: a column of the filter is not in the file.
    """

    def condition(c: Condition) -> str:
        column, operator, values = c
        quoted = ", ".join("'" + v.replace("'", "''") + "'" for v in values) or "NULL"
        return f"COALESCE(upper(trim({columns[column]})), '') {'IN' if operator == 'in' else 'NOT IN'} ({quoted})"

    return " AND ".join("(" + " OR ".join(condition(c) for c in group) + ")" for group in where)


def pandas_mask(where: Where, frame: pd.DataFrame) -> pd.Series:
    """Rows of a block that pass a filter.

    Args:
        where: filter.
        frame: block with upper-case columns.

    Returns:
        Boolean mask.

    Raises:
        KeyError: a column of the filter is not in the file.
    """
    mask = pd.Series(True, index=frame.index)
    for group in where:
        passed = pd.Series(False, index=frame.index)
        for column, operator, values in group:
            found = frame[column].fillna("").astype(str).str.strip().str.upper().isin(values)
            passed |= found if operator == "in" else ~found
        mask &= passed
    return mask
