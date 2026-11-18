"""Run AI_TABULAR_PREDICTION and score its predictions against the real answers.

Used by the notebook 01_RPT-1.6_AI_TABULAR_PREDICTION.ipynb:
    1. prediction_configuration  build the CONFIGURATION JSON from target task types
    2. run_tabular_prediction    select context and query rows from one table, call the
                                 procedure and return its rows as a DataFrame
    3. pivot_predictions         one row per ID, typed prediction and confidence per target
    4. score_predictions         metrics per target next to simple baselines
"""

import json
import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from hdbcli import dbapi

from . import sql_builder
from .hana_client import HanaClient
from .test_tables import CONTEXT, QUERY, SPLIT_COLUMN, read_query


TABLE_VARIABLES = "table variables"
TEMPORARY_TABLES = "temporary tables"


@dataclass
class PredictionRun:
    """Result of one AI_TABULAR_PREDICTION call.

    Attributes:
        results: Procedure output: ID, COLUMN_NAME, PREDICTED_VALUE, CONFIDENCE.
        seconds: Wall-clock duration of the call.
        sql: The statement that was sent.
        mode: How the inputs were passed: TABLE_VARIABLES or TEMPORARY_TABLES.
        fallback_reason: Error of the table-variables attempt when the fallback was used.
    """

    results: pd.DataFrame
    seconds: float
    sql: str
    mode: str
    fallback_reason: Optional[str] = None


def prediction_configuration(task_types: Dict[str, str]) -> str:
    """Return the CONFIGURATION JSON for the given target columns.

    Args:
        task_types: Mapping of target column to "classification" or "regression".

    Returns:
        JSON text such as {"target_columns": [{"name": "SALARY", "task_type": "regression"}]}.
    """
    return json.dumps(
        {"target_columns": [{"name": name, "task_type": task} for name, task in task_types.items()]}
    )


def _run_with_temporary_tables(
    client: HanaClient,
    remote_source: str,
    table_name: str,
    context_select: str,
    predict_select: str,
    id_column: str,
    configuration: str,
) -> PredictionRun:
    """Copy the inputs into local temporary tables, call the procedure, then drop them."""
    context_table, predict_table, create_statements = sql_builder.temporary_input_tables(
        table_name, context_select, predict_select
    )
    for temporary in (context_table, predict_table):
        try:
            client.execute(f"DROP TABLE {temporary}")  # leftover from an earlier run in this connection
        except dbapi.Error:
            pass
    for statement in create_statements:
        client.execute(statement)
    sql = sql_builder.test_prediction_block(remote_source, context_table, predict_table, id_column, configuration)
    try:
        started = time.perf_counter()
        results = read_query(client, sql)
        seconds = time.perf_counter() - started
    finally:
        for temporary in (context_table, predict_table):
            client.execute(f"DROP TABLE {temporary}")
    full_sql = ";\n".join(create_statements) + ";\n" + sql
    return PredictionRun(results=results, seconds=seconds, sql=full_sql, mode=TEMPORARY_TABLES)


def run_tabular_prediction(
    client: HanaClient,
    remote_source: str,
    table: str,
    columns: Sequence[str],
    id_column: str,
    task_types: Dict[str, str],
    mode: Optional[str] = None,
) -> PredictionRun:
    """Call AI_TABULAR_PREDICTION once on a table that holds context and query rows.

    The context and predict inputs are selected from `table` with its SPLIT column.
    With mode None, table variables are tried first (no extra objects); if SAP HANA
    rejects them, the call is repeated with local temporary tables.

    Args:
        client: Open SAP HANA connection.
        remote_source: Remote source that points to the RPT deployment.
        table: Validated SCHEMA.TABLE with all rows and the SPLIT column.
        columns: All columns of the table, in order.
        id_column: Column that identifies each row.
        task_types: Mapping of target column to task type.
        mode: TABLE_VARIABLES, TEMPORARY_TABLES, or None for automatic fallback.

    Returns:
        The PredictionRun with the raw output, duration, SQL and the mode that worked.

    Raises:
        hdbcli.dbapi.Error: When the call fails in the requested mode (or in both modes).
    """
    configuration = prediction_configuration(task_types)
    context_select, predict_select = sql_builder.split_selects(
        table, columns, list(task_types), SPLIT_COLUMN, CONTEXT, QUERY
    )

    fallback_reason = None
    if mode in (None, TABLE_VARIABLES):
        sql = sql_builder.prediction_with_table_variables(
            remote_source, context_select, predict_select, id_column, configuration
        )
        try:
            started = time.perf_counter()
            results = read_query(client, sql)
            return PredictionRun(results, time.perf_counter() - started, sql, TABLE_VARIABLES)
        except dbapi.Error as error:
            if mode == TABLE_VARIABLES:
                raise
            fallback_reason = str(error)

    run = _run_with_temporary_tables(
        client, remote_source, table.split(".")[-1], context_select, predict_select, id_column, configuration
    )
    run.fallback_reason = fallback_reason
    return run


def pivot_predictions(results: pd.DataFrame, task_types: Dict[str, str]) -> pd.DataFrame:
    """Turn the procedure output (one row per predicted value) into one row per ID.

    PREDICTED_VALUE is returned as text; regression targets are converted to numbers.

    Args:
        results: Procedure output with ID, COLUMN_NAME, PREDICTED_VALUE, CONFIDENCE.
        task_types: Mapping of target column to task type.

    Returns:
        DataFrame indexed by ID with, per target, a column <TARGET>_PRED and <TARGET>_CONFIDENCE.
    """
    wide = results.pivot(index="ID", columns="COLUMN_NAME", values=["PREDICTED_VALUE", "CONFIDENCE"])
    output = pd.DataFrame(index=wide.index)
    for target, task in task_types.items():
        predicted = wide[("PREDICTED_VALUE", target)]
        output[f"{target}_PRED"] = pd.to_numeric(predicted) if task == "regression" else predicted
        output[f"{target}_CONFIDENCE"] = pd.to_numeric(wide[("CONFIDENCE", target)])
    return output


def score_predictions(
    merged: pd.DataFrame,
    context: pd.DataFrame,
    task_types: Dict[str, str],
    positive_labels: Optional[Dict[str, str]] = None,
    top_n: int = 50,
) -> pd.DataFrame:
    """Compute metrics per target and compare them with simple baselines.

    Regression: mean absolute error, against always guessing the context median.
    Classification: accuracy, against always guessing the most frequent context class.
    Binary classification with a positive label: share of real positives among the
    top_n rows ranked by the model, against the share of positives overall (random pick).
    The procedure returns only the confidence of the predicted class, so the score of
    the positive class is approximated as confidence when the positive class is
    predicted and 1 - confidence otherwise.

    Args:
        merged: Real answers joined with pivot_predictions output (columns <TARGET>,
            <TARGET>_PRED, <TARGET>_CONFIDENCE).
        context: Context rows, used for the baselines.
        task_types: Mapping of target column to task type.
        positive_labels: Optional positive class per binary target, for the top_n metric.
        top_n: Number of top-ranked rows for the hit-rate metric.

    Returns:
        DataFrame with one row per metric: target, metric, model, baseline.
    """
    positive_labels = positive_labels or {}
    rows = []
    for target, task in task_types.items():
        actual = merged[target]
        predicted = merged[f"{target}_PRED"]
        if task == "regression":
            actual_values = actual.astype(float)
            baseline = float(context[target].astype(float).median())
            rows.append({
                "target": target, "metric": "mean absolute error",
                "model": float(np.mean(np.abs(predicted - actual_values))),
                "baseline": float(np.mean(np.abs(baseline - actual_values))),
            })
            continue

        majority = context[target].mode().iloc[0]
        rows.append({
            "target": target, "metric": "accuracy",
            "model": float(np.mean(predicted == actual)),
            "baseline": float(np.mean(actual == majority)),
        })
        positive = positive_labels.get(target)
        if positive is not None:
            confidence = merged[f"{target}_CONFIDENCE"]
            positive_score = np.where(predicted == positive, confidence, 1 - confidence)
            top = np.argsort(-positive_score)[:top_n]
            rows.append({
                "target": target, "metric": f"top-{top_n} hit rate ({positive})",
                "model": float(np.mean(actual.to_numpy()[top] == positive)),
                "baseline": float(np.mean(actual == positive)),
            })
    return pd.DataFrame(rows)
