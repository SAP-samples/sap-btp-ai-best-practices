"""Prepare a holdout split and store it in one SAP HANA Cloud table.

Used by the notebook 01_RPT-1.6_AI_TABULAR_PREDICTION.ipynb:
    1. add_split_column    mark each row as context or as a row to predict
    2. infer_column_types  choose a SAP HANA column type for every column
    3. write_table         create (or replace) a column table and insert the rows in batches
    4. read_query          run a query and return the result as a DataFrame

All rows, including the real answers of the rows to predict, live in one table.
The context and predict inputs of AI_TABULAR_PREDICTION are selected from it at
call time (see sql_builder.prediction_from_split_table), so no extra tables are kept.
"""

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import validate_identifier
from .hana_client import HanaClient

# Name of the column that marks the holdout split, and its two values.
SPLIT_COLUMN = "SPLIT"
CONTEXT = "CONTEXT"
QUERY = "QUERY"


def add_split_column(
    data: pd.DataFrame,
    id_column: str,
    query_rows: int,
    id_prefix: Optional[str] = None,
) -> pd.DataFrame:
    """Return a copy of the table with a SPLIT column: QUERY for the first rows, CONTEXT for the rest.

    The first `query_rows` rows become the rows to predict. This matches the split of
    notebook 01_RPT-1.6_predict.ipynb, so results can be compared with the REST run.

    Args:
        data: Full table with ID, feature and target columns.
        id_column: Column that identifies each row.
        query_rows: Number of rows to predict.
        id_prefix: Optional text put in front of every ID (for example "emp-"), so
            numeric-looking IDs stay text.

    Returns:
        The table with the extra SPLIT column.

    Raises:
        ValueError: If the ID column is missing, IDs are not unique, the data already
            has a SPLIT column, or query_rows is out of range.
    """
    if id_column not in data.columns:
        raise ValueError(f"Column {id_column} not found in the data")
    if SPLIT_COLUMN in data.columns:
        raise ValueError(f"The data already has a {SPLIT_COLUMN} column")
    if not 0 < query_rows < len(data):
        raise ValueError(f"query_rows must be between 1 and {len(data) - 1}")

    table = data.copy()
    if id_prefix:
        table[id_column] = id_prefix + table[id_column].astype(str)
    if table[id_column].duplicated().any():
        raise ValueError(f"Column {id_column} contains duplicate IDs")
    table[SPLIT_COLUMN] = [QUERY if position < query_rows else CONTEXT for position in range(len(table))]
    return table


def infer_column_types(data: pd.DataFrame) -> Dict[str, str]:
    """Choose a SAP HANA column type for every column of a DataFrame.

    Integer columns become INTEGER (BIGINT when out of range), other numeric
    columns DOUBLE, everything else NVARCHAR sized to the longest value.
    Numeric types matter: AI_TABULAR_PREDICTION reads the column types, and a
    regression target must be numeric.

    Args:
        data: The table to store.

    Returns:
        Mapping of column name to SAP HANA type, in column order.
    """
    types: Dict[str, str] = {}
    for column in data.columns:
        series = data[column]
        if pd.api.types.is_bool_dtype(series):
            types[column] = "NVARCHAR(5)"
        elif pd.api.types.is_integer_dtype(series):
            fits_int32 = series.min() >= -(2**31) and series.max() < 2**31
            types[column] = "INTEGER" if fits_int32 else "BIGINT"
        elif pd.api.types.is_numeric_dtype(series):
            types[column] = "DOUBLE"
        else:
            longest = int(series.dropna().astype(str).str.len().max() or 1)
            # Round up to a multiple of 16 to leave some room, within NVARCHAR limits.
            types[column] = f"NVARCHAR({min(5000, max(16, math.ceil(longest / 16) * 16))})"
    return types


def _to_database_value(value):
    """Convert one pandas/numpy value to a value the HANA driver accepts (NaN -> None)."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return str(bool(value))
    return value


def write_table(
    client: HanaClient,
    schema: str,
    table: str,
    data: pd.DataFrame,
    replace: bool = True,
    batch_size: int = 500,
) -> None:
    """Create a column table for a DataFrame and insert all rows, with a progress bar.

    Args:
        client: Open SAP HANA connection.
        schema: Target schema.
        table: Target table name.
        data: Rows to store. Column names must be plain identifiers.
        replace: Drop the table first when it already exists. When False and the
            table exists, a ValueError is raised.
        batch_size: Number of rows per INSERT batch.

    Raises:
        ValueError: If the table exists and replace is False, or a name is invalid.
    """
    schema = validate_identifier(schema, "Schema")
    table = validate_identifier(table, "Table")
    columns: List[str] = [validate_identifier(c, "Column") for c in data.columns]
    types = infer_column_types(data)
    full_name = f'"{schema}"."{table}"'

    if client.table_exists(schema, table):
        if not replace:
            raise ValueError(f"Table {schema}.{table} already exists; set replace=True to recreate it")
        client.execute(f"DROP TABLE {full_name}")

    column_sql = ", ".join(f'"{c}" {types[original]}' for c, original in zip(columns, data.columns))
    client.execute(f"CREATE COLUMN TABLE {full_name} ({column_sql})")

    insert_sql = f"INSERT INTO {full_name} VALUES ({', '.join('?' for _ in columns)})"
    rows = [[_to_database_value(v) for v in row] for row in data.itertuples(index=False, name=None)]
    for start in tqdm(range(0, len(rows), batch_size), desc=f"{schema}.{table}", unit="batch"):
        client.execute_many(insert_sql, rows[start:start + batch_size])


def read_query(client: HanaClient, sql: str, params: Sequence = ()) -> pd.DataFrame:
    """Run a query (or an anonymous block ending in SELECT) and return a DataFrame.

    Args:
        client: Open SAP HANA connection.
        sql: The query.
        params: Values for the ? placeholders.

    Returns:
        The result with the database column names.
    """
    columns, rows = client.query(sql, params)
    return pd.DataFrame.from_records(rows, columns=columns)
