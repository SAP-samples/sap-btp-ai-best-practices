"""Connect SAP HANA Cloud to an SAP AI Core tabular RPT deployment for AI_TABULAR_PREDICTION.

Runs the steps of setup_rpt_remote_source.sql against SAP HANA Cloud, filling in
the values from an SAP AI Core X.509 service key file:

    1. Create the PSE (if missing) and store the service key's client certificate in it
    2. Optionally add public root certificates to the PSE
    3. Create the remote source (sapgenaihub adapter) pointing to the RPT deployment
    4. Check the remote source with CHECK_REMOTE_SOURCE
    5. Grant EXECUTE on the remote source to users or roles
    6. Optionally call AI_TABULAR_PREDICTION on your own tables and print the result

SAP HANA connection settings are read from environment variables: HANA_ADDRESS,
HANA_PORT (default 443), HANA_USER, HANA_PASSWORD. Without --env-file, a .env file
in the current folder (or next to this script) is loaded automatically if present.

Examples:
    # Install the dependencies
    pip install -r requirements.txt

    # Show the SQL that would run, without connecting (private key redacted)
    python setup_rpt_remote_source.py --service-key aicore_x509_key.json \
        --deployment-id d1234567890abcde --dry-run

    # Run the setup with the connection settings from .env
    python setup_rpt_remote_source.py --service-key aicore_x509_key.json \
        --deployment-id d1234567890abcde --env-file .env

    # Run the setup, grant access to a role and add the root certificates bundled with hana-ml
    python setup_rpt_remote_source.py --service-key aicore_x509_key.json \
        --deployment-id d1234567890abcde --env-file .env \
        --grant-to RPT_USER_ROLE --hana-ml-root-certs

    # Replace an existing remote source, e.g. to point it to another deployment
    python setup_rpt_remote_source.py --service-key aicore_x509_key.json \
        --deployment-id d0987654321fedcb --env-file .env --replace

    # Setup plus a test prediction on your own tables
    python setup_rpt_remote_source.py --service-key aicore_x509_key.json \
        --deployment-id d1234567890abcde --env-file .env \
        --test-context-table MY_SCHEMA.LEADS_HISTORY --test-predict-table MY_SCHEMA.LEADS_NEW \
        --test-id-column LEAD_ID \
        --test-config '{"target_columns": [{"name": "CONVERTED", "task_type": "classification"}]}'

    # Only the test prediction, on an existing setup
    python setup_rpt_remote_source.py --service-key aicore_x509_key.json \
        --deployment-id d1234567890abcde --env-file .env --skip-setup \
        --test-context-table MY_SCHEMA.LEADS_HISTORY --test-predict-table MY_SCHEMA.LEADS_NEW \
        --test-id-column LEAD_ID
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import List

from hdbcli import dbapi
from rich.console import Console

from rpt_hana.config import (
    ServiceKey,
    SetupOptions,
    find_default_env_file,
    load_hana_settings,
    load_service_key,
    validate_identifier,
    validate_table_name,
)
from rpt_hana.hana_client import HanaClient
from rpt_hana.steps import plan_steps, print_plan, run_steps, run_test_call


def parse_arguments(argv: List[str]) -> argparse.Namespace:
    """Define and parse the command-line arguments.

    Args:
        argv: Arguments without the program name.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--service-key", required=True, type=Path,
                        help="SAP AI Core service key JSON created with an X.509 certificate")
    parser.add_argument("--deployment-id", required=True,
                        help="ID of the RPT foundation model deployment on SAP AI Core")
    parser.add_argument("--resource-group", default="default",
                        help="SAP AI Core resource group of the deployment (default: default)")
    parser.add_argument("--pse-name", default="RPT_PSE", help="PSE name (default: RPT_PSE)")
    parser.add_argument("--remote-source-name", default="RPT_REMOTE_SOURCE",
                        help="Remote source name (default: RPT_REMOTE_SOURCE)")
    parser.add_argument("--grant-to", action="append", default=[], metavar="USER_OR_ROLE",
                        help="User or role that gets EXECUTE on the remote source (repeatable)")
    parser.add_argument("--root-cert", action="append", default=[], type=Path, metavar="PEM_FILE",
                        help="PEM file of a root certificate to add to the PSE (repeatable)")
    parser.add_argument("--hana-ml-root-certs", action="store_true",
                        help="Add the root certificates bundled with the installed hana-ml package")
    parser.add_argument("--replace", action="store_true",
                        help="Drop and recreate the remote source if it already exists")
    parser.add_argument("--env-file", type=Path,
                        help="File with the HANA_* variables (default: .env in the current "
                             "folder, then next to this script)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the SQL statements without connecting to SAP HANA Cloud")
    parser.add_argument("--skip-setup", action="store_true",
                        help="Do not run the setup steps; only run the test call")
    parser.add_argument("--test-context-table", help="[SCHEMA.]TABLE with known target values")
    parser.add_argument("--test-predict-table", help="[SCHEMA.]TABLE with the rows to predict")
    parser.add_argument("--test-id-column", help="ID column present in both test tables")
    parser.add_argument("--test-config",
                        help="JSON with target_columns for the test call, or @file.json")
    return parser.parse_args(argv)


def hana_ml_root_certificates() -> List[Path]:
    """Return the root certificate files bundled with the installed hana-ml package.

    hana-ml adds these certificates (DigiCert TLS RSA4096 Root G5 and ISRG Root X1)
    to the PSE when it creates an SAP AI Core remote source itself.

    Returns:
        Paths of the bundled PEM files.

    Raises:
        ValueError: If hana-ml is not installed or contains no certificate files.
    """
    spec = importlib.util.find_spec("hana_ml")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("hana-ml is not installed; use --root-cert with your own PEM files instead")
    folder = Path(list(spec.submodule_search_locations)[0]) / "agents" / "certificates"
    files = sorted(folder.glob("*.pem"))
    if not files:
        raise ValueError(f"No certificate files found in {folder}")
    return files


def read_test_configuration(value: str) -> str:
    """Return the test configuration JSON, read from a file when the value starts with @.

    Args:
        value: JSON text, or @ followed by a file path.

    Returns:
        The JSON text, checked to be valid JSON with a target_columns list.

    Raises:
        ValueError: If the JSON is invalid or has no target_columns list.
    """
    text = Path(value[1:]).read_text(encoding="utf-8") if value.startswith("@") else value
    parsed = json.loads(text)
    if not isinstance(parsed.get("target_columns"), list):
        raise ValueError('--test-config must be a JSON object with a "target_columns" list')
    return json.dumps(parsed)


def build_options(args: argparse.Namespace) -> SetupOptions:
    """Validate the arguments and turn them into SetupOptions.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The validated options.

    Raises:
        ValueError: If a name is not a plain identifier, a certificate file is
            missing, or the test arguments are incomplete.
    """
    root_files = list(args.root_cert)
    if args.hana_ml_root_certs:
        root_files.extend(hana_ml_root_certificates())
    for path in root_files:
        if not path.is_file():
            raise ValueError(f"Root certificate file not found: {path}")

    test_values = [args.test_context_table, args.test_predict_table, args.test_id_column]
    if any(test_values) and not all(test_values):
        raise ValueError(
            "The test call needs --test-context-table, --test-predict-table and --test-id-column"
        )

    return SetupOptions(
        deployment_id=args.deployment_id.strip(),
        resource_group=args.resource_group.strip(),
        pse_name=validate_identifier(args.pse_name, "PSE name"),
        remote_source_name=validate_identifier(args.remote_source_name, "Remote source name"),
        grantees=[validate_identifier(name, "Grantee") for name in args.grant_to],
        root_cert_files=root_files,
        replace=args.replace,
        test_context_table=(validate_table_name(args.test_context_table, "Context table")
                            if args.test_context_table else None),
        test_predict_table=(validate_table_name(args.test_predict_table, "Predict table")
                            if args.test_predict_table else None),
        test_id_column=(validate_identifier(args.test_id_column, "ID column")
                        if args.test_id_column else None),
        test_configuration=read_test_configuration(args.test_config) if args.test_config else None,
    )


def main(argv: List[str]) -> int:
    """Run the setup and return the process exit code.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        0 on success, 1 when validation, a required step or the test call failed.
    """
    console = Console()
    args = parse_arguments(argv)

    try:
        key = load_service_key(args.service_key)
        options = build_options(args)
    except (OSError, ValueError) as error:
        console.print(f"[red]Configuration error:[/red] {error}")
        return 1

    # Dry run: assume nothing exists yet and print every statement.
    if args.dry_run:
        print_plan(plan_steps(key, options, pse_exists=False, remote_source_exists=False), console)
        return 0

    # Without --env-file, use a .env in the current folder or next to this script, if present.
    env_file = args.env_file or find_default_env_file(Path(__file__).resolve().parent)
    if env_file is not None:
        console.print(f"Reading SAP HANA connection settings from {env_file}")
    try:
        settings = load_hana_settings(env_file)
    except (OSError, ValueError) as error:
        console.print(f"[red]Configuration error:[/red] {error}")
        return 1

    try:
        return run_with_connection(HanaClient(settings), key, options, args.skip_setup, console)
    except dbapi.Error as error:
        console.print(
            f"[red]Connection error:[/red] {error}\n"
            f"Check HANA_ADDRESS ({settings.address}), HANA_PORT ({settings.port}), "
            f"HANA_USER ({settings.user}) and HANA_PASSWORD."
        )
        return 1


def run_with_connection(client: HanaClient, key: ServiceKey, options: SetupOptions,
                        skip_setup: bool, console: Console) -> int:
    """Open the connection, run the setup steps and the optional test call.

    Args:
        client: HanaClient that is not yet connected; it connects in the with block.
        key: The validated X.509 service key.
        options: The validated setup options.
        skip_setup: When True, only the test call is run.
        console: Rich console used for output.

    Returns:
        The process exit code: 0 on success, 1 when a required step or the test call failed.

    Raises:
        hdbcli.dbapi.Error: When the connection cannot be opened.
    """
    with client:
        if not skip_setup:
            # Look at what already exists so a second run does not fail on CREATE.
            source_exists = client.remote_source_exists(options.remote_source_name)
            steps = plan_steps(
                key,
                options,
                pse_exists=client.pse_exists(options.pse_name),
                remote_source_exists=source_exists,
            )
            if source_exists and not options.replace:
                console.print(
                    f"Remote source {options.remote_source_name} already exists and is kept. "
                    "Use --replace to recreate it with the current deployment ID."
                )
            if not run_steps(client, steps, console):
                return 1
            console.print("[green]Setup finished.[/green]")

        if options.run_test_call:
            return 0 if run_test_call(client, options, console) else 1

    console.print(
        "No test call requested. Run AI_TABULAR_PREDICTION in the SQL console, or re-run "
        "with --skip-setup and the --test-* arguments."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
