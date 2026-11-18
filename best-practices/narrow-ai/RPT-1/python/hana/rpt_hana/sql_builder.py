"""Build the SQL statements of the RPT remote source setup.

Each function returns one SQL statement as a string, matching the steps of
setup_rpt_remote_source.sql. Identifiers are expected to be validated already
(see config.validate_identifier); values placed inside string literals are
escaped here. No function in this module talks to the database.
"""

import re
import textwrap
from pathlib import Path
from typing import List, Sequence, Tuple

from .config import ServiceKey

REDACTED = "<redacted>"


def sql_literal(value: str) -> str:
    """Escape a value for use inside a single-quoted SQL string literal.

    Args:
        value: Raw text.

    Returns:
        The text with every single quote doubled, without surrounding quotes.
    """
    return value.replace("'", "''")


def normalize_pem(pem: str) -> str:
    """Return a PEM certificate with standard 64-character lines.

    Some PEM files store the whole certificate on one line. This rebuilds the
    standard layout: header line, base64 body in 64-character lines, footer line.

    Args:
        pem: Certificate text in PEM format, on one or several lines.

    Returns:
        The certificate in standard PEM layout.

    Raises:
        ValueError: If the text has no BEGIN/END CERTIFICATE markers.
    """
    match = re.search(r"-----BEGIN CERTIFICATE-----(.*?)-----END CERTIFICATE-----", pem, re.S)
    if not match:
        raise ValueError("Not a PEM certificate (BEGIN/END CERTIFICATE markers missing)")
    body = re.sub(r"\s+", "", match.group(1))
    lines = "\n".join(textwrap.wrap(body, 64))
    return f"-----BEGIN CERTIFICATE-----\n{lines}\n-----END CERTIFICATE-----"


def root_certificate_name(pem_file: Path) -> str:
    """Derive a database certificate name from a PEM file name.

    Args:
        pem_file: Path of the PEM file, for example DIGICERTG5.pem.

    Returns:
        A plain identifier such as RPT_ROOT_DIGICERTG5.
    """
    stem = re.sub(r"[^A-Za-z0-9_]", "_", pem_file.stem).upper()
    return f"RPT_ROOT_{stem}"


def create_pse(pse_name: str) -> str:
    """Return the statement that creates an empty PSE."""
    return f"CREATE PSE {pse_name}"


def set_own_certificate(pse_name: str, key: ServiceKey, redact: bool = False) -> str:
    """Return the statement that stores the service key's private key and certificate in the PSE.

    The private key comes first, followed by the certificate, as described in
    SAP Help (Create a Generative AI Hub Remote Source).

    Args:
        pse_name: Name of the PSE.
        key: The X.509 service key.
        redact: Replace the private key and certificate with a marker, for printing.

    Returns:
        The ALTER PSE ... SET OWN CERTIFICATE statement.
    """
    bundle = REDACTED if redact else f"{key.private_key}\n{key.certificate}"
    return f"ALTER PSE {pse_name} SET OWN CERTIFICATE '\n{sql_literal(bundle)}\n'"


def create_certificate(cert_name: str, pem: str) -> str:
    """Return the statement that stores a public root certificate in the database."""
    return f"CREATE CERTIFICATE {cert_name} FROM '{sql_literal(normalize_pem(pem))}'"


def add_certificate_to_pse(pse_name: str, cert_name: str) -> str:
    """Return the statement that adds a stored certificate to the PSE as trusted certificate."""
    return f"ALTER PSE {pse_name} ADD CERTIFICATE {cert_name}"


def drop_remote_source(remote_source_name: str) -> str:
    """Return the statement that removes an existing remote source and its dependent objects."""
    return f"DROP REMOTE SOURCE {remote_source_name} CASCADE"


def create_remote_source(
    remote_source_name: str,
    pse_name: str,
    key: ServiceKey,
    deployment_id: str,
    resource_group: str,
) -> str:
    """Return the CREATE REMOTE SOURCE statement for the sapgenaihub adapter.

    Args:
        remote_source_name: Name of the remote source.
        pse_name: PSE that holds the client certificate.
        key: The X.509 service key (provides aiApiUrl, authUrl and clientId).
        deployment_id: ID of the RPT foundation model deployment.
        resource_group: SAP AI Core resource group of the deployment.

    Returns:
        The statement. It contains no secrets: the credentials are in the PSE.
    """
    configuration = ";\n     ".join(
        [
            f"aiApiUrl={key.ai_api_url}",
            f"authUrl={key.cert_url}",
            f"resourceGroup={resource_group}",
            f"deploymentId={deployment_id}",
            f"clientId={key.client_id}",
        ]
    )
    return (
        f'CREATE REMOTE SOURCE {remote_source_name} ADAPTER "sapgenaihub" CONFIGURATION\n'
        f"    '{sql_literal(configuration)}'\n"
        f"WITH CREDENTIAL TYPE 'X509' PSE {pse_name}"
    )


def check_remote_source(remote_source_name: str) -> str:
    """Return the statement that asks SAP HANA to connect to the remote source."""
    return f"CALL CHECK_REMOTE_SOURCE('{sql_literal(remote_source_name)}')"


def grant_execute(remote_source_name: str, grantee: str) -> str:
    """Return the statement that lets a user or role use the remote source."""
    return f"GRANT EXECUTE ON REMOTE SOURCE {remote_source_name} TO {grantee}"


def quote_table(table: str) -> str:
    """Quote a validated TABLE or SCHEMA.TABLE name, for example "MY_SCHEMA"."RPT_BP_EXAMPLE"."""
    return ".".join(f'"{part}"' for part in table.split("."))


def split_selects(
    table: str,
    columns: Sequence[str],
    target_columns: Sequence[str],
    split_column: str,
    context_value: str,
    query_value: str,
) -> Tuple[str, str]:
    """Return the two SELECT statements that read the context and the rows to predict from one table.

    The split column itself is never sent to the model. The predict SELECT leaves
    out the target columns, so the real answers stay in the table but are not sent.

    Args:
        table: Validated SCHEMA.TABLE that holds all rows.
        columns: All columns of the table, in order.
        target_columns: Columns to predict.
        split_column: Column that marks context and query rows.
        context_value: Value of split_column for context rows.
        query_value: Value of split_column for rows to predict.

    Returns:
        (context SELECT, predict SELECT).
    """
    context_columns = [c for c in columns if c != split_column]
    predict_columns = [c for c in context_columns if c not in target_columns]
    source = quote_table(table)

    def select(selected: Sequence[str], value: str) -> str:
        column_list = ", ".join(f'"{c}"' for c in selected)
        return f"SELECT {column_list} FROM {source} WHERE \"{split_column}\" = '{sql_literal(value)}'"

    return select(context_columns, context_value), select(predict_columns, query_value)


def prediction_with_table_variables(
    remote_source_name: str,
    context_select: str,
    predict_select: str,
    id_column: str,
    configuration: str,
) -> str:
    """Return a SQLScript block that passes the inputs as table variables (no extra objects).

    SAP Help shows AI_TABULAR_PREDICTION with table names. Whether table variables are
    accepted as well is one of the points to test; if not, use the temporary tables
    variant (temporary_input_tables + test_prediction_block).

    Args:
        remote_source_name: Remote source to use.
        context_select: SELECT that returns the context rows.
        predict_select: SELECT that returns the rows to predict.
        id_column: Column present in both inputs.
        configuration: JSON with target_columns.

    Returns:
        The DO BEGIN ... END block, ending with SELECT of the results.
    """
    return (
        "DO BEGIN\n"
        f"  lt_context = {context_select};\n"
        f"  lt_predict = {predict_select};\n"
        "  CALL AI_TABULAR_PREDICTION(\n"
        "    REMOTE_SOURCE_SCHEMA_NAME => NULL,\n"
        f"    REMOTE_SOURCE_NAME        => '{sql_literal(remote_source_name)}',\n"
        "    CONTEXT_TABLE             => :lt_context,\n"
        "    PREDICT_TABLE             => :lt_predict,\n"
        f"    ID_COLUMN_NAME            => '{sql_literal(id_column)}',\n"
        f"    CONFIGURATION             => '{sql_literal(configuration)}',\n"
        "    PREDICT_RESULTS           => lt_results\n"
        "  );\n"
        "  SELECT * FROM :lt_results;\n"
        "END"
    )


def temporary_input_tables(table_name: str, context_select: str, predict_select: str) -> Tuple[str, str, List[str]]:
    """Return statements that copy the inputs into local temporary tables.

    Local temporary tables (names starting with #) exist only in the current
    connection and are removed when it closes, so nothing stays in the database.

    Args:
        table_name: Base name, for example RPT_BP_EXAMPLE.
        context_select: SELECT that returns the context rows.
        predict_select: SELECT that returns the rows to predict.

    Returns:
        (context table name, predict table name, CREATE statements).
    """
    context_table = f"#{table_name}_CONTEXT"
    predict_table = f"#{table_name}_PREDICT"
    statements = [
        f"CREATE LOCAL TEMPORARY COLUMN TABLE {context_table} AS ({context_select}) WITH DATA",
        f"CREATE LOCAL TEMPORARY COLUMN TABLE {predict_table} AS ({predict_select}) WITH DATA",
    ]
    return context_table, predict_table, statements


def test_prediction_block(
    remote_source_name: str,
    context_table: str,
    predict_table: str,
    id_column: str,
    configuration: str = None,
) -> str:
    """Return an anonymous SQLScript block that calls AI_TABULAR_PREDICTION and selects the result.

    The output table parameter is captured in a table variable and returned with
    SELECT, so a database client can fetch it like a normal query result.

    Args:
        remote_source_name: Remote source to use.
        context_table: Table with known target values.
        predict_table: Table with the rows to predict (target columns left out).
        id_column: Column present in both tables.
        configuration: JSON with target_columns. When None, an empty target_columns
            list is sent, so the model infers the task type of every target column.

    Returns:
        The DO BEGIN ... END block.
    """
    default_configuration = '{"target_columns": []}'
    config_value = f"'{sql_literal(configuration or default_configuration)}'"
    return (
        "DO BEGIN\n"
        "  CALL AI_TABULAR_PREDICTION(\n"
        "    REMOTE_SOURCE_SCHEMA_NAME => NULL,\n"
        f"    REMOTE_SOURCE_NAME        => '{sql_literal(remote_source_name)}',\n"
        f"    CONTEXT_TABLE             => {context_table},\n"
        f"    PREDICT_TABLE             => {predict_table},\n"
        f"    ID_COLUMN_NAME            => '{sql_literal(id_column)}',\n"
        f"    CONFIGURATION             => {config_value},\n"
        "    PREDICT_RESULTS           => lt_results\n"
        "  );\n"
        "  SELECT * FROM :lt_results;\n"
        "END"
    )
