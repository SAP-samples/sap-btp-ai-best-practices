"""Configuration objects and loaders for the RPT remote source setup.

Everything that comes from outside the script is read and validated here:
- the SAP AI Core service key (must be an X.509 key),
- the SAP HANA Cloud connection settings (environment variables or a .env file),
- the setup options chosen on the command line.
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# Plain SQL identifier: letters, digits and underscores, not starting with a digit.
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class ServiceKey:
    """Values of an SAP AI Core X.509 service key needed by the remote source.

    Attributes:
        ai_api_url: SAP AI Core API URL (serviceurls.AI_API_URL).
        cert_url: Certificate-based authentication URL (certurl). Used as authUrl.
        client_id: OAuth client ID (clientid).
        certificate: Client certificate in PEM format, with real line breaks.
        private_key: Private key in PEM format, with real line breaks. Secret.
    """

    ai_api_url: str
    cert_url: str
    client_id: str
    certificate: str
    private_key: str


@dataclass(frozen=True)
class HanaSettings:
    """Connection settings for the SAP HANA Cloud database.

    Attributes:
        address: Host name of the SAP HANA Cloud instance (SQL endpoint, without port).
        port: SQL port, 443 for SAP HANA Cloud.
        user: Database user that runs the setup.
        password: Password of that user. Secret.
    """

    address: str
    port: int
    user: str
    password: str


@dataclass
class SetupOptions:
    """Choices for one run of the setup.

    Attributes:
        deployment_id: ID of the RPT foundation model deployment on SAP AI Core.
        resource_group: SAP AI Core resource group of that deployment.
        pse_name: Name of the PSE that stores the client certificate.
        remote_source_name: Name of the remote source to create.
        grantees: Users or roles that receive EXECUTE on the remote source.
        root_cert_files: PEM files of root certificates to add to the PSE (optional step).
        replace: Drop and recreate the remote source if it already exists.
        test_context_table: Context table for the optional test call ([SCHEMA.]TABLE).
        test_predict_table: Predict table for the optional test call ([SCHEMA.]TABLE).
        test_id_column: ID column for the optional test call.
        test_configuration: JSON configuration for the test call, or None to let the model infer.
    """

    deployment_id: str
    resource_group: str = "default"
    pse_name: str = "RPT_PSE"
    remote_source_name: str = "RPT_REMOTE_SOURCE"
    grantees: List[str] = field(default_factory=list)
    root_cert_files: List[Path] = field(default_factory=list)
    replace: bool = False
    test_context_table: Optional[str] = None
    test_predict_table: Optional[str] = None
    test_id_column: Optional[str] = None
    test_configuration: Optional[str] = None

    @property
    def run_test_call(self) -> bool:
        """Return True when all values needed for the test call are set."""
        return bool(self.test_context_table and self.test_predict_table and self.test_id_column)


def load_service_key(path: Path) -> ServiceKey:
    """Read an SAP AI Core service key JSON file and check that it is an X.509 key.

    Args:
        path: Path to the service key file downloaded from the SAP BTP cockpit.

    Returns:
        The validated ServiceKey.

    Raises:
        ValueError: If the file is not valid JSON or a required value is missing,
            for example when the key was created with a client secret instead of X.509.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Service key file is not valid JSON: {exc}") from exc

    # Some exports wrap the key in a "credentials" object.
    if "credentials" in data and isinstance(data["credentials"], dict):
        data = data["credentials"]

    if "clientsecret" in data and "certificate" not in data:
        raise ValueError(
            "This service key uses a client secret. The sapgenaihub remote source needs a key "
            'created with {"xsuaa": {"credential-type": "x509"}}.'
        )

    values = {
        "ai_api_url": data.get("serviceurls", {}).get("AI_API_URL"),
        "cert_url": data.get("certurl"),
        "client_id": data.get("clientid"),
        "certificate": data.get("certificate"),
        "private_key": data.get("key"),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError(f"Service key is missing required values: {', '.join(missing)}")

    # json.loads already turns "\n" escapes into real line breaks; trim surrounding whitespace.
    return ServiceKey(**{name: value.strip() for name, value in values.items()})


def load_hana_settings(env_file: Optional[Path] = None) -> HanaSettings:
    """Read the SAP HANA Cloud connection settings from environment variables.

    Variables: HANA_ADDRESS, HANA_PORT (default 443), HANA_USER, HANA_PASSWORD.

    Args:
        env_file: Optional .env file loaded before reading the variables.
            Variables already set in the environment take precedence.

    Returns:
        The HanaSettings.

    Raises:
        ValueError: If env_file does not exist, a required variable is missing
            or the port is not a number.
    """
    if env_file is not None:
        if not Path(env_file).is_file():
            raise ValueError(f".env file not found: {env_file}")
        from dotenv import load_dotenv  # imported here so the dependency is only needed with a .env file

        load_dotenv(env_file, override=False)

    required = ["HANA_ADDRESS", "HANA_USER", "HANA_PASSWORD"]
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError(f"Missing environment variables: {', '.join(missing)}")

    port_text = os.environ.get("HANA_PORT", "443")
    if not port_text.isdigit():
        raise ValueError(f"HANA_PORT must be a number, got {port_text!r}")

    return HanaSettings(
        address=os.environ["HANA_ADDRESS"],
        port=int(port_text),
        user=os.environ["HANA_USER"],
        password=os.environ["HANA_PASSWORD"],
    )


def find_default_env_file(script_folder: Path) -> Optional[Path]:
    """Look for a .env file when none was given on the command line.

    The current working folder is checked first, then the folder of the script.

    Args:
        script_folder: Folder that contains setup_rpt_remote_source.py.

    Returns:
        The first .env file found, or None when there is none.
    """
    for folder in (Path.cwd(), script_folder):
        candidate = folder / ".env"
        if candidate.is_file():
            return candidate
    return None


def validate_identifier(name: str, what: str) -> str:
    """Check that a name is a plain SQL identifier and return it in upper case.

    Args:
        name: The name to check, for example a PSE or remote source name.
        what: Description used in the error message.

    Returns:
        The name in upper case, as SAP HANA stores unquoted identifiers.

    Raises:
        ValueError: If the name contains characters other than letters, digits and underscores.
    """
    if not _IDENTIFIER.match(name):
        raise ValueError(f"{what} must contain only letters, digits and underscores: {name!r}")
    return name.upper()


def validate_table_name(name: str, what: str) -> str:
    """Check a table name of the form TABLE or SCHEMA.TABLE and return it in upper case.

    Args:
        name: Table name, optionally qualified with a schema.
        what: Description used in the error message.

    Returns:
        The validated name in upper case.

    Raises:
        ValueError: If a part of the name is not a plain SQL identifier.
    """
    parts = name.split(".")
    if len(parts) > 2:
        raise ValueError(f"{what} must be TABLE or SCHEMA.TABLE: {name!r}")
    return ".".join(validate_identifier(part, what) for part in parts)
