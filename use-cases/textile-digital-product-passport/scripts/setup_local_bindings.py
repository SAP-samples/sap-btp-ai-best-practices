"""Local Cloud Foundry service bindings for the application.

The deployed API reads every credential (AI Core, HANA, XSUAA, the usage-hash
salt and, in the public showcase, the proxy credential) from Cloud Foundry
``VCAP_SERVICES``. On a laptop this
script writes the same structure into the gitignored ``vcap-local.json`` file
at the repository root (mode 0600), which the API reads only outside Cloud
Foundry and never with ``APP_ENV=production``.

Service instance names come from the committed ``services.json`` (names only,
no secrets). Credentials are fetched through the CF v3 API with ``cf curl``:
service keys for managed services (created when missing) and the instance
credentials for user-provided services. No credential value is ever printed.

Commands:

* ``local`` (default): write ``vcap-local.json`` for every service marked
  ``"local": true`` in ``services.json`` (AI Core and HANA). XSUAA is skipped
  by default because local runs use ``AUTH_MODE=local``; add it with
  ``--include xsuaa`` to validate real tokens locally. The AI Core instance
  name follows ``AICORE_INSTANCE`` (shell, then ``api/.env``), exactly like
  ``deploy.sh``.
* ``hana-ups``: one-time migration helper. Creates (or updates) the HANA
  user-provided service from the ``HANA_ADDRESS``, ``HANA_PORT``,
  ``HANA_USER`` and ``HANA_PASSWORD`` values in ``api/.env``, through a
  temporary 0600 file that is deleted afterwards. ``HANA_SCHEMA`` is copied
  into the binding's ``schema`` only with ``--with-schema``: the binding's
  schema becomes ``currentSchema``, so copying a variable the app never read
  silently points it at other (possibly empty) tables.
* ``public-proxy``: used by ``./deploy.sh public``. Creates the user-provided
  service holding the public deployment's proxy credential (a random 32-byte
  hex ``proxy_token``) when it does not exist, and checks its type and tag when
  it does. ``--rotate`` replaces the value; restage both public apps after.
  The value is generated with ``secrets`` and passed through a temporary 0600
  file; it is never printed and never written to ``vcap-local.json``.
* ``usage-salt``: used by ``./deploy.sh``. Creates the user-provided service
  holding the random salt for hashing user ids in the persisted LLM usage
  events (``{"salt": "<64 hex chars>"}``, tag ``usage-salt``) when it does not
  exist; an existing salt is always kept so stored hashes stay comparable.
  Bound to both API deployments; never written to ``vcap-local.json``.
* ``status``: show which services ``vcap-local.json`` contains and its age.

Prerequisites: ``cf login`` to the CF target in ``services.json`` (an empty
``org`` / ``space`` there means "the currently targeted one").

Examples:
    .venv/bin/python scripts/setup_local_bindings.py
    .venv/bin/python scripts/setup_local_bindings.py local --include xsuaa
    .venv/bin/python scripts/setup_local_bindings.py hana-ups --env-file api/.env
    .venv/bin/python scripts/setup_local_bindings.py hana-ups --with-schema
    .venv/bin/python scripts/setup_local_bindings.py public-proxy
    .venv/bin/python scripts/setup_local_bindings.py public-proxy --rotate
    .venv/bin/python scripts/setup_local_bindings.py usage-salt
    .venv/bin/python scripts/setup_local_bindings.py status
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICES_FILE = REPO_ROOT / "services.json"
LOCAL_VCAP_FILE = REPO_ROOT / "vcap-local.json"
USER_PROVIDED = "user-provided"
# Keys copied from a HANA user-provided service into the local binding.
HANA_KEYS = ("host", "port", "user", "password", "schema", "certificate", "encrypt", "sslValidateCertificate")
# api/.env keys used by the one-time HANA migration (hana-ups command).
HANA_ENV_TO_CREDENTIAL = {
    "HANA_ADDRESS": "host",
    "HANA_PORT": "port",
    "HANA_USER": "user",
    "HANA_PASSWORD": "password",
    "HANA_SCHEMA": "schema",
}


# Kinds whose credentials must never be copied to a laptop.
NEVER_LOCAL_KINDS = {"public-proxy", "usage-salt"}
# Public apps that read the proxy credential (restaged after a rotation).
# The public showcase keeps the default app names (manifest-public.yaml).
PUBLIC_PROXY_APPS = ("textile-dpp-api", "textile-dpp")
# The AI Core instance name can be overridden like in deploy.sh.
AICORE_INSTANCE_VARIABLE = "AICORE_INSTANCE"


class SetupError(RuntimeError):
    """A setup step failed; the message never contains credential values."""


def run_cf(*args: str) -> str:
    """Run a cf CLI command and return its stdout.

    Args:
        *args: cf arguments, e.g. ``("curl", "/v3/spaces")``.

    Returns:
        Standard output of the command.

    Raises:
        SetupError: The command failed (only the command name is reported,
            because cf output can contain credentials).
    """
    environment = {**os.environ, "CF_TRACE": "false", "CF_COLOR": "false"}
    result = subprocess.run(["cf", *args], capture_output=True, text=True, env=environment, check=False)
    if result.returncode != 0:
        raise SetupError(f"'cf {args[0]}' failed; run 'cf login' and check the target in services.json")
    return result.stdout


def cf_json(path: str) -> dict[str, Any]:
    """Call the CF v3 API and parse its JSON response.

    Args:
        path: API path starting with ``/v3/``.

    Returns:
        Parsed JSON object.

    Raises:
        SetupError: The call failed or returned an API error.
    """
    document = json.loads(run_cf("curl", path) or "{}")
    if not isinstance(document, dict) or document.get("errors"):
        raise SetupError(f"CF API request failed for {path.split('?')[0]}")
    return document


def load_services_config() -> dict[str, Any]:
    """Read and minimally validate ``services.json``.

    Returns:
        Parsed configuration.

    Raises:
        SetupError: The file is missing or malformed.
    """
    if not SERVICES_FILE.exists():
        raise SetupError(f"{SERVICES_FILE.name} not found at the repository root")
    config = json.loads(SERVICES_FILE.read_text(encoding="utf-8"))
    if not isinstance(config.get("services"), dict) or not isinstance(config.get("target"), dict):
        raise SetupError("services.json needs 'target' and 'services' objects")
    return config


def current_space_guid(config: dict[str, Any]) -> str:
    """Check the CF target matches services.json and return the space GUID.

    Args:
        config: Parsed services.json.

    Returns:
        GUID of the targeted space.

    Raises:
        SetupError: Not logged in, or targeting another API/org/space.
    """
    target_output = run_cf("target")
    fields = {}
    for line in target_output.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip().lower()] = value.strip()
    expected = config["target"]
    for key, label in (("api", "api endpoint"), ("org", "org"), ("space", "space")):
        if expected.get(key) and fields.get(label) != expected[key]:
            raise SetupError(
                f"CF target {label} is '{fields.get(label)}' but services.json expects '{expected[key]}'"
            )
    space = expected.get("space") or fields.get("space")
    if not space:
        raise SetupError("No CF space targeted; run 'cf target -s <space>'")
    return run_cf("space", space, "--guid").strip()


def instance_name(kind: str, entry: dict[str, Any]) -> str:
    """Return the CF instance name of a service kind.

    The AI Core instance name can be overridden with ``AICORE_INSTANCE`` (shell
    first, then ``api/.env``), the same lookup ``deploy.sh`` uses; every other
    kind uses the name from services.json.

    Args:
        kind: Logical service kind (key in services.json).
        entry: Its services.json entry.

    Returns:
        Service instance name.
    """
    if kind == "aicore":
        override = os.getenv(AICORE_INSTANCE_VARIABLE, "").strip()
        env_file = REPO_ROOT / "api" / ".env"
        if not override and env_file.exists():
            from dotenv import dotenv_values

            override = str(dotenv_values(env_file).get(AICORE_INSTANCE_VARIABLE) or "").strip()
        if override:
            return override
    return entry["name"]


def service_instance(name: str, space_guid: str) -> dict[str, Any]:
    """Return the CF v3 resource of a service instance by name.

    Args:
        name: Service instance name.
        space_guid: Space GUID.

    Returns:
        Service instance resource.

    Raises:
        SetupError: The instance does not exist in the space.
    """
    query = f"/v3/service_instances?names={name.replace(' ', '%20')}&space_guids={space_guid}"
    resources = cf_json(query).get("resources") or []
    if not resources:
        raise SetupError(f"Service instance '{name}' not found in the target space")
    return resources[0]


def managed_service_key_credentials(instance: dict[str, Any], key_name: str) -> dict[str, Any]:
    """Return the credentials of a service key, creating the key if needed.

    Args:
        instance: Service instance resource.
        key_name: Service key name from services.json.

    Returns:
        Service key credentials.
    """
    query = f"/v3/service_credential_bindings?type=key&names={key_name}&service_instance_guids={instance['guid']}"
    keys = cf_json(query).get("resources") or []
    if not keys:
        run_cf("create-service-key", instance["name"], key_name, "--wait")
        keys = cf_json(query).get("resources") or []
        if not keys:
            raise SetupError(f"Service key '{key_name}' could not be created for '{instance['name']}'")
    details = cf_json(f"/v3/service_credential_bindings/{keys[0]['guid']}/details")
    credentials = details.get("credentials")
    if not isinstance(credentials, dict) or not credentials:
        raise SetupError(f"Service key '{key_name}' returned no credentials")
    return credentials


def user_provided_credentials(instance: dict[str, Any], kind: str) -> dict[str, Any]:
    """Return the credentials of a user-provided service instance.

    Args:
        instance: Service instance resource.
        kind: Logical service kind (``hana`` keeps only SQL connection keys).

    Returns:
        Credentials object.
    """
    credentials = cf_json(f"/v3/service_instances/{instance['guid']}/credentials")
    if kind == "hana":
        credentials = {key: credentials[key] for key in HANA_KEYS if key in credentials}
    if not credentials:
        raise SetupError(f"User-provided service '{instance['name']}' has no credentials")
    return credentials


def write_private_json(path: Path, document: dict[str, Any]) -> None:
    """Atomically write a JSON file readable only by the current user (0600).

    Args:
        path: Destination file.
        document: JSON-serializable content.
    """
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def command_local(include: list[str]) -> int:
    """Write vcap-local.json from services.json (the ``local`` command).

    Args:
        include: Extra service kinds to include even if ``"local": false``
            (for example ``xsuaa`` to test real tokens locally).

    Returns:
        Process exit code.
    """
    refused = sorted(NEVER_LOCAL_KINDS.intersection(include))
    if refused:
        raise SetupError(f"{', '.join(refused)} is used only inside Cloud Foundry and is never written locally")
    config = load_services_config()
    space_guid = current_space_guid(config)
    selected = {
        kind: entry
        for kind, entry in config["services"].items()
        if (entry.get("local") or kind in include) and kind not in NEVER_LOCAL_KINDS
    }
    vcap: dict[str, list[dict[str, Any]]] = {}
    for kind, entry in tqdm(selected.items(), desc="Fetching bindings", unit="service"):
        name = instance_name(kind, entry)
        instance = service_instance(name, space_guid)
        label = entry.get("label") or kind
        if label == USER_PROVIDED:
            credentials = user_provided_credentials(instance, kind)
        else:
            credentials = managed_service_key_credentials(instance, entry.get("key") or f"{name}-local")
        vcap.setdefault(label, []).append(
            {
                "label": label,
                "name": name,
                "binding_name": kind,
                "tags": entry.get("tags") or [kind],
                "credentials": credentials,
            }
        )
    write_private_json(
        LOCAL_VCAP_FILE,
        {"VCAP_SERVICES": vcap, "meta": {"generated_epoch": int(time.time()), "services": sorted(selected)}},
    )
    print(f"Wrote {LOCAL_VCAP_FILE.name} (mode 0600) with: {', '.join(sorted(selected))}")
    skipped = sorted(set(config["services"]) - set(selected))
    if skipped:
        print(f"Skipped (Cloud Foundry only): {', '.join(skipped)}")
    print("Start the API locally with AUTH_MODE=local (see docs/service-bindings.md).")
    return 0


def command_hana_ups(env_file: Path, with_schema: bool = False) -> int:
    """Create or update the HANA user-provided service from api/.env values.

    Args:
        env_file: Path of the .env file holding the former HANA_* variables.
        with_schema: Also copy ``HANA_SCHEMA`` into the binding's ``schema``.
            Off by default: only enable it when the app really used
            ``HANA_SCHEMA`` (for example as ``currentSchema``) before.

    Returns:
        Process exit code.
    """
    from dotenv import dotenv_values

    config = load_services_config()
    entry = config["services"].get("hana") or {}
    name = entry.get("name")
    if not name or entry.get("label") != USER_PROVIDED:
        raise SetupError("services.json must define services.hana as a user-provided service")
    space_guid = current_space_guid(config)
    values = dotenv_values(env_file)
    credentials = {
        credential_key: str(values.get(env_key) or "").strip()
        for env_key, credential_key in HANA_ENV_TO_CREDENTIAL.items()
    }
    missing = [env for env, key in HANA_ENV_TO_CREDENTIAL.items() if key != "schema" and not credentials[key]]
    if missing:
        raise SetupError(f"{env_file} is missing {', '.join(missing)}")
    if not with_schema or not credentials["schema"]:
        credentials.pop("schema")
    credentials.update({"encrypt": True, "sslValidateCertificate": True})

    try:
        service_instance(name, space_guid)
        exists = True
    except SetupError:
        exists = False
    descriptor, temporary = tempfile.mkstemp(prefix="hana-ups-", suffix=".json")
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(credentials, handle)
        tags = ",".join(entry.get("tags") or ["hana"])
        if exists:
            run_cf("update-user-provided-service", name, "-p", temporary, "-t", tags)
            print(f"Updated user-provided service '{name}'. Restage bound apps to apply it.")
        else:
            run_cf("create-user-provided-service", name, "-p", temporary, "-t", tags)
            print(f"Created user-provided service '{name}'.")
    finally:
        os.unlink(temporary)
    return 0


def ensure_secret_service(kind: str, secret_key: str, rotate: bool) -> str:
    """Create, check or rotate a tagged user-provided service holding one random secret.

    The service is named ``services.<kind>.name`` in services.json, tagged with
    its tags, and holds ``{secret_key: "<64 lowercase hex chars>"}``. The value
    is generated with ``secrets`` and passed to cf through a temporary 0600
    file; it is never printed.

    Args:
        kind: services.json kind, e.g. ``public-proxy`` or ``usage-salt``.
        secret_key: Credential key holding the random value.
        rotate: Replace the value of an existing service.

    Returns:
        ``"created"``, ``"kept"`` or ``"rotated"``.

    Raises:
        SetupError: services.json lacks the entry, or an instance with that
            name exists but is not a user-provided service with the tag.
    """
    config = load_services_config()
    entry = config["services"].get(kind) or {}
    name = entry.get("name")
    tags = entry.get("tags") or []
    if not name or entry.get("label") != USER_PROVIDED or not tags:
        raise SetupError(f"services.json must define services.{kind} as a tagged user-provided service")
    space_guid = current_space_guid(config)
    try:
        instance = service_instance(name, space_guid)
    except SetupError:
        instance = None
    if instance is not None:
        if instance.get("type") != USER_PROVIDED or tags[0] not in (instance.get("tags") or []):
            raise SetupError(f"'{name}' exists but is not a user-provided service tagged '{tags[0]}'")
        if not rotate:
            return "kept"

    descriptor, temporary = tempfile.mkstemp(prefix=f"{kind}-", suffix=".json")
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({secret_key: secrets.token_hex(32)}, handle)
        command = "create-user-provided-service" if instance is None else "update-user-provided-service"
        run_cf(command, name, "-p", temporary, "-t", ",".join(tags))
    finally:
        os.unlink(temporary)
    return "created" if instance is None else "rotated"


def command_public_proxy(rotate: bool) -> int:
    """Ensure the public deployment's proxy credential service exists.

    The service is a user-provided service named ``services.public-proxy.name``
    in services.json, tagged with its first tag, holding
    ``{"proxy_token": "<64 lowercase hex chars>"}``. Only the two public apps
    bind it (manifest-public.yaml).

    Args:
        rotate: Replace the value of an existing service.

    Returns:
        Process exit code.

    Raises:
        SetupError: See :func:`ensure_secret_service`.
    """
    name = load_services_config()["services"].get("public-proxy", {}).get("name")
    outcome = ensure_secret_service("public-proxy", "proxy_token", rotate)
    if outcome == "kept":
        print(f"Public proxy service '{name}' exists; keeping its credential.")
    elif outcome == "created":
        print(f"Created user-provided service '{name}' with a new proxy credential.")
    else:
        print(f"Rotated the proxy credential of '{name}'. Restage both public apps together:")
        for app in PUBLIC_PROXY_APPS:
            print(f"  cf restage {app}")
    return 0


def command_usage_salt() -> int:
    """Ensure the usage-hash salt service exists (never rotated).

    Rotating the salt would make new user hashes incomparable with the ones
    already stored in ``DPP_KG_LLM_USAGE``, so an existing service is kept.

    Returns:
        Process exit code.

    Raises:
        SetupError: See :func:`ensure_secret_service`.
    """
    name = load_services_config()["services"].get("usage-salt", {}).get("name")
    outcome = ensure_secret_service("usage-salt", "salt", rotate=False)
    if outcome == "kept":
        print(f"Usage-salt service '{name}' exists; keeping its salt.")
    else:
        print(f"Created user-provided service '{name}' with a new usage-hash salt.")
    return 0


def command_status() -> int:
    """Print which services vcap-local.json contains and how old it is.

    Returns:
        Process exit code (1 when the file is missing).
    """
    if not LOCAL_VCAP_FILE.exists():
        print(f"{LOCAL_VCAP_FILE.name} is missing; run: .venv/bin/python scripts/setup_local_bindings.py")
        return 1
    document = json.loads(LOCAL_VCAP_FILE.read_text(encoding="utf-8"))
    meta = document.get("meta") or {}
    age_days = (time.time() - float(meta.get("generated_epoch") or 0)) / 86400
    print(f"{LOCAL_VCAP_FILE.name}: services={', '.join(meta.get('services') or [])} age={age_days:.1f} days")
    if age_days >= 7:
        print("Service keys may have been rotated; refresh with the 'local' command.")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Arguments without the program name.

    Returns:
        Parsed namespace with ``command`` and its options.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command")
    local = sub.add_parser("local", help="write vcap-local.json (default)")
    local.add_argument("--include", action="append", default=[], help="extra service kind, e.g. xsuaa")
    hana = sub.add_parser("hana-ups", help="create/update the HANA user-provided service from api/.env")
    hana.add_argument("--env-file", type=Path, default=REPO_ROOT / "api" / ".env")
    hana.add_argument(
        "--with-schema",
        action="store_true",
        help="also copy HANA_SCHEMA into the binding (default: login user's own schema)",
    )
    proxy = sub.add_parser("public-proxy", help="create/check the public deployment's proxy credential service")
    proxy.add_argument("--rotate", action="store_true", help="replace the value of an existing service")
    sub.add_parser("usage-salt", help="create the usage-hash salt service if it is missing")
    sub.add_parser("status", help="show vcap-local.json contents summary")
    args = parser.parse_args(argv)
    if args.command is None:
        args.command, args.include = "local", []
    return args


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Optional argument list (defaults to sys.argv[1:]).

    Returns:
        Process exit code.
    """
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.command == "hana-ups":
            return command_hana_ups(args.env_file, args.with_schema)
        if args.command == "public-proxy":
            return command_public_proxy(args.rotate)
        if args.command == "usage-salt":
            return command_usage_salt()
        if args.command == "status":
            return command_status()
        return command_local(args.include)
    except SetupError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
