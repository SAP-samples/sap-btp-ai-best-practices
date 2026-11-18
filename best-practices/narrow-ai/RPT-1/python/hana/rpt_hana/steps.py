"""Plan and run the setup steps, with a progress bar and a readable report.

The steps follow setup_rpt_remote_source.sql:
    1. PSE with the client certificate of the X.509 service key
    2. Optional public root certificates in the PSE
    3. Remote source (sapgenaihub adapter) pointing to the RPT deployment
    4. CHECK_REMOTE_SOURCE
    5. GRANT EXECUTE ON REMOTE SOURCE
    6. Optional test call of AI_TABULAR_PREDICTION on the user's own tables
"""

from dataclasses import dataclass
from typing import List, Optional

from hdbcli import dbapi
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.syntax import Syntax
from rich.table import Table

from . import sql_builder
from .config import ServiceKey, SetupOptions
from .hana_client import HanaClient


@dataclass
class Step:
    """One SQL statement of the setup.

    Attributes:
        title: Short description shown in the progress bar and the report.
        sql: Statement that is executed. May contain secrets.
        display_sql: Statement shown to the user, with secrets replaced.
        optional: When True, a failure is reported as a warning and the setup continues.
    """

    title: str
    sql: str
    display_sql: str
    optional: bool = False


def plan_steps(
    key: ServiceKey,
    options: SetupOptions,
    pse_exists: Optional[bool],
    remote_source_exists: bool,
) -> List[Step]:
    """Build the ordered list of statements for this run.

    Args:
        key: The X.509 service key.
        options: Names, deployment and optional settings chosen by the user.
        pse_exists: True or False when known, None when it could not be checked.
        remote_source_exists: Whether the remote source already exists.

    Returns:
        The steps to run. Objects that already exist are skipped, except the PSE
        certificate, which is always set again so a rotated certificate is picked up.
    """
    steps: List[Step] = []
    pse = options.pse_name
    source = options.remote_source_name

    # Step 1: PSE. With unknown state, CREATE PSE is tried and a failure
    # (typically "already exists") is only a warning.
    if pse_exists is not True:
        statement = sql_builder.create_pse(pse)
        steps.append(Step(f"Create PSE {pse}", statement, statement, optional=pse_exists is None))
    steps.append(
        Step(
            f"Set client certificate in PSE {pse}",
            sql_builder.set_own_certificate(pse, key),
            sql_builder.set_own_certificate(pse, key, redact=True),
        )
    )

    # Step 2: optional root certificates. Re-runs fail with "already exists",
    # which is harmless, so these steps never stop the setup.
    for pem_file in options.root_cert_files:
        cert_name = sql_builder.root_certificate_name(pem_file)
        create = sql_builder.create_certificate(cert_name, pem_file.read_text(encoding="utf-8"))
        add = sql_builder.add_certificate_to_pse(pse, cert_name)
        steps.append(Step(f"Store root certificate {cert_name}", create, create, optional=True))
        steps.append(Step(f"Add {cert_name} to PSE {pse}", add, add, optional=True))

    # Step 3: remote source. An existing one is only replaced on request.
    create_source = sql_builder.create_remote_source(
        source, pse, key, options.deployment_id, options.resource_group
    )
    if remote_source_exists and options.replace:
        drop = sql_builder.drop_remote_source(source)
        steps.append(Step(f"Drop existing remote source {source}", drop, drop))
    if not remote_source_exists or options.replace:
        steps.append(Step(f"Create remote source {source}", create_source, create_source))

    # Step 4: connection check. Optional because it is not yet confirmed that
    # CHECK_REMOTE_SOURCE supports the sapgenaihub adapter.
    check = sql_builder.check_remote_source(source)
    steps.append(Step(f"Check remote source {source}", check, check, optional=True))

    # Step 5: grants.
    for grantee in options.grantees:
        grant = sql_builder.grant_execute(source, grantee)
        steps.append(Step(f"Grant EXECUTE on {source} to {grantee}", grant, grant))

    return steps


def print_plan(steps: List[Step], console: Console) -> None:
    """Print the statements of a plan without running them (secrets redacted).

    Args:
        steps: The planned steps.
        console: Rich console used for output.
    """
    for number, step in enumerate(steps, start=1):
        suffix = " (optional, warning only on failure)" if step.optional else ""
        console.rule(f"Step {number}: {step.title}{suffix}")
        console.print(Syntax(step.display_sql + ";", "sql", word_wrap=True))


def run_steps(client: HanaClient, steps: List[Step], console: Console) -> bool:
    """Run the steps in order with a progress bar.

    Args:
        client: Open connection to SAP HANA Cloud.
        steps: Steps from plan_steps.
        console: Rich console used for output.

    Returns:
        True when every required step succeeded, False when a required step failed.
        The run stops at the first failing required step.
    """
    with Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task = progress.add_task("Setting up", total=len(steps))
        for step in steps:
            progress.update(task, description=step.title)
            try:
                client.execute(step.sql)
                console.print(f"[green]OK[/green]      {step.title}")
            except dbapi.Error as error:
                if step.optional:
                    console.print(f"[yellow]WARNING[/yellow] {step.title}: {error}")
                else:
                    console.print(f"[red]FAILED[/red]  {step.title}: {error}")
                    console.print(Syntax(step.display_sql + ";", "sql", word_wrap=True))
                    return False
            progress.advance(task)
    return True


def run_test_call(client: HanaClient, options: SetupOptions, console: Console, max_rows: int = 20) -> bool:
    """Call AI_TABULAR_PREDICTION on the user's tables and print the first results.

    Args:
        client: Open connection to SAP HANA Cloud.
        options: Setup options with the test table names, ID column and configuration.
        console: Rich console used for output.
        max_rows: Maximum number of result rows printed.

    Returns:
        True when the call returned results, False when it failed.
    """
    block = sql_builder.test_prediction_block(
        options.remote_source_name,
        options.test_context_table,
        options.test_predict_table,
        options.test_id_column,
        options.test_configuration,
    )
    with console.status("Calling AI_TABULAR_PREDICTION"):
        try:
            columns, rows = client.query(block)
        except dbapi.Error as error:
            console.print(f"[red]FAILED[/red]  Test call: {error}")
            console.print("Statement that was sent:")
            console.print(Syntax(block + ";", "sql", word_wrap=True))
            return False

    console.print(f"[green]OK[/green]      Test call returned {len(rows)} prediction rows")
    table = Table(*columns)
    for row in rows[:max_rows]:
        table.add_row(*("" if value is None else str(value) for value in row))
    console.print(table)
    if len(rows) > max_rows:
        console.print(f"(first {max_rows} of {len(rows)} rows shown)")
    return True
