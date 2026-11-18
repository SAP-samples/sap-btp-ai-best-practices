"""Offline checks for the rpt_hana support modules (no database, no network).

Covers config (service key and name validation), sql_builder (setup statements,
private key redaction, prediction call shapes), test_tables (split column, column
types, upload through a recording fake client) and evaluation (result pivot and
metrics). The fixtures are small hand-written tables, not real data.

Run from the hana/ folder (or with the path from anywhere else), in the environment
where requirements.txt is installed:
    python tests/test_hana_offline.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rpt_hana import evaluation, sql_builder  # noqa: E402
from rpt_hana.config import load_service_key, validate_identifier, validate_table_name  # noqa: E402
from rpt_hana.test_tables import (  # noqa: E402
    CONTEXT,
    QUERY,
    SPLIT_COLUMN,
    add_split_column,
    infer_column_types,
    write_table,
)

# Structure of an X.509 service key; values are placeholders, not credentials.
X509_KEY = {
    "serviceurls": {"AI_API_URL": "https://api.ai.example.invalid"},
    "clientid": "sb-example|aicore!b1",
    "certurl": "https://example.authentication.cert.example.invalid",
    "url": "https://example.authentication.example.invalid",
    "certificate": "-----BEGIN CERTIFICATE-----\nCERTBODY\n-----END CERTIFICATE-----\n",
    "key": "-----BEGIN RSA PRIVATE KEY-----\nKEYBODY\n-----END RSA PRIVATE KEY-----\n",
    "credential-type": "x509",
}


def write_json(folder: Path, name: str, content: dict) -> Path:
    """Write a JSON file into a temporary folder and return its path."""
    path = folder / name
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


class RecordingClient:
    """Stand-in for HanaClient that records statements instead of sending them."""

    def __init__(self, existing_tables=()):
        self.statements = []
        self.inserted_rows = []
        self._existing = set(existing_tables)

    def table_exists(self, schema, table):
        return f"{schema}.{table}" in self._existing

    def execute(self, sql):
        self.statements.append(sql)

    def execute_many(self, sql, rows):
        self.statements.append(sql)
        self.inserted_rows.extend(rows)


def test_service_key() -> None:
    """X.509 keys load with real line breaks; client-secret keys are rejected."""
    with tempfile.TemporaryDirectory() as folder:
        key = load_service_key(write_json(Path(folder), "x509.json", X509_KEY))
        assert key.cert_url == X509_KEY["certurl"]
        assert key.private_key.startswith("-----BEGIN RSA PRIVATE KEY-----\nKEYBODY")

        secret_key = {"clientid": "x", "clientsecret": "y", "url": "z", "serviceurls": {"AI_API_URL": "u"}}
        try:
            load_service_key(write_json(Path(folder), "secret.json", secret_key))
        except ValueError as error:
            assert "client secret" in str(error)
        else:
            raise AssertionError("client-secret key was accepted")


def test_identifiers() -> None:
    """Names are upper-cased; anything but letters, digits and underscores is rejected."""
    assert validate_identifier("rpt_pse", "PSE") == "RPT_PSE"
    assert validate_table_name("my_schema.rpt_bp_example", "Table") == "MY_SCHEMA.RPT_BP_EXAMPLE"
    for bad in ["x;drop", "a b", "1abc", "a.b.c"]:
        try:
            validate_table_name(bad, "Table") if "." in bad else validate_identifier(bad, "Name")
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} was accepted")


def test_setup_statements() -> None:
    """PSE and remote source statements match SAP Help; the private key is redacted for display."""
    with tempfile.TemporaryDirectory() as folder:
        key = load_service_key(write_json(Path(folder), "x509.json", X509_KEY))

    secret = sql_builder.set_own_certificate("RPT_PSE", key)
    assert secret.index("PRIVATE KEY") < secret.index("BEGIN CERTIFICATE")
    shown = sql_builder.set_own_certificate("RPT_PSE", key, redact=True)
    assert "KEYBODY" not in shown and sql_builder.REDACTED in shown

    source = sql_builder.create_remote_source("RPT_REMOTE_SOURCE", "RPT_PSE", key, "d123", "default")
    assert 'ADAPTER "sapgenaihub"' in source
    assert f"authUrl={X509_KEY['certurl']}" in source  # certurl, not url
    assert "deploymentId=d123" in source and "WITH CREDENTIAL TYPE 'X509' PSE RPT_PSE" in source
    assert sql_builder.sql_literal("it's") == "it''s"


def test_prediction_statements() -> None:
    """Inputs are selected from one table; the predict input has no split or target columns."""
    columns = ["ID", "AGE", "SALARY", "FLIGHT_RISK", SPLIT_COLUMN]
    context_sql, predict_sql = sql_builder.split_selects(
        "S.RPT_BP_EXAMPLE", columns, ["SALARY", "FLIGHT_RISK"], SPLIT_COLUMN, CONTEXT, QUERY
    )
    context_columns = context_sql.split(" FROM ")[0]
    predict_columns = predict_sql.split(" FROM ")[0]
    assert f'"{SPLIT_COLUMN}"' not in context_columns and '"SALARY"' in context_columns
    assert '"SALARY"' not in predict_columns and '"FLIGHT_RISK"' not in predict_columns
    assert f"= '{QUERY}'" in predict_sql

    block = sql_builder.prediction_with_table_variables(
        "RPT_REMOTE_SOURCE", context_sql, predict_sql, "ID", evaluation.prediction_configuration({"SALARY": "regression"})
    )
    assert "CONTEXT_TABLE             => :lt_context" in block
    assert block.strip().startswith("DO BEGIN") and "SELECT * FROM :lt_results" in block

    context_table, predict_table, creates = sql_builder.temporary_input_tables("RPT_BP_EXAMPLE", "SELECT 1", "SELECT 2")
    assert context_table == "#RPT_BP_EXAMPLE_CONTEXT" and predict_table == "#RPT_BP_EXAMPLE_PREDICT"
    assert all(s.startswith("CREATE LOCAL TEMPORARY COLUMN TABLE") for s in creates)


def test_split_types_and_upload() -> None:
    """The first rows become QUERY, IDs get the prefix, types are numeric where needed, NaN becomes NULL."""
    data = pd.DataFrame(
        {
            "ID": [1, 2, 3, 4],
            "AGE": [30, 41, 25, 52],
            "LAT": [1.5, np.nan, 2.5, 3.0],
            "SALARY": [50000, 60000, 55000, 70000],
            "FLIGHT_RISK": ["No", "Yes", "No", "No"],
        }
    )
    table = add_split_column(data, "ID", query_rows=1, id_prefix="emp-")
    assert table[SPLIT_COLUMN].tolist() == [QUERY, CONTEXT, CONTEXT, CONTEXT]
    assert table["ID"].tolist()[0] == "emp-1"

    types = infer_column_types(table)
    assert types["SALARY"] == "INTEGER" and types["LAT"] == "DOUBLE" and types["ID"].startswith("NVARCHAR")

    client = RecordingClient(existing_tables={"S.RPT_BP_EXAMPLE"})
    write_table(client, "S", "RPT_BP_EXAMPLE", table)
    assert client.statements[0] == 'DROP TABLE "S"."RPT_BP_EXAMPLE"'
    assert client.statements[1].startswith('CREATE COLUMN TABLE "S"."RPT_BP_EXAMPLE"')
    assert len(client.inserted_rows) == 4
    assert client.inserted_rows[1][2] is None  # NaN -> NULL


def test_pivot_and_scores() -> None:
    """Procedure output becomes one row per ID; metrics are computed against baselines."""
    results = pd.DataFrame(
        [
            {"ID": "emp-1", "COLUMN_NAME": "SALARY", "PREDICTED_VALUE": "50000.0", "CONFIDENCE": None},
            {"ID": "emp-1", "COLUMN_NAME": "FLIGHT_RISK", "PREDICTED_VALUE": "Yes", "CONFIDENCE": 0.8},
            {"ID": "emp-2", "COLUMN_NAME": "SALARY", "PREDICTED_VALUE": "61000.0", "CONFIDENCE": None},
            {"ID": "emp-2", "COLUMN_NAME": "FLIGHT_RISK", "PREDICTED_VALUE": "No", "CONFIDENCE": 0.9},
        ]
    )
    tasks = {"SALARY": "regression", "FLIGHT_RISK": "classification"}
    predictions = evaluation.pivot_predictions(results, tasks)
    assert predictions.loc["emp-2", "SALARY_PRED"] == 61000.0  # text converted to a number

    actual = pd.DataFrame({"SALARY": [50000, 60000], "FLIGHT_RISK": ["Yes", "No"]}, index=["emp-1", "emp-2"])
    context = pd.DataFrame({"SALARY": [40000, 60000, 80000], "FLIGHT_RISK": ["No", "No", "Yes"]})
    report = evaluation.score_predictions(actual.join(predictions), context, tasks, {"FLIGHT_RISK": "Yes"}, top_n=1)
    by_metric = report.set_index("metric")
    assert by_metric.loc["mean absolute error", "model"] == 500.0
    # Baseline guesses the context median 60000: errors 10000 and 0, mean 5000.
    assert by_metric.loc["mean absolute error", "baseline"] == 5000.0
    assert by_metric.loc["accuracy", "model"] == 1.0
    assert by_metric.loc["top-1 hit rate (Yes)", "model"] == 1.0


def main() -> None:
    """Run every check and report the result."""
    checks = [
        test_service_key,
        test_identifiers,
        test_setup_statements,
        test_prediction_statements,
        test_split_types_and_upload,
        test_pivot_and_scores,
    ]
    for check in checks:
        check()
        print(f"ok  {check.__name__}")
    print(f"{len(checks)} offline checks passed")


if __name__ == "__main__":
    main()
