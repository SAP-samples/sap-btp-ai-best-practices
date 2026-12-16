"""Generate a local copy of the AI Core service binding (``vcap-local.json``).

On Cloud Foundry the API gets AI Core credentials from its service binding
(``VCAP_SERVICES``). On a laptop there is no binding, so this script creates
(or reuses) a dedicated service key on the AI Core instance through the cf
CLI and writes it in binding format to ``<repo>/vcap-local.json``
(gitignored, mode 0600). The API loads that file at startup.

Nobody copies secrets by hand: if the credentials go stale, re-run this
script with ``--rotate`` to delete and recreate the key.

Prerequisites:
    cf login -a https://api.cf.<region>.hana.ondemand.com   # and target org/space

Example commands:
    # Create or reuse the key and write vcap-local.json
    .venv/bin/python api/scripts/setup_local_bindings.py

    # Credentials rejected (invalid_client)? Recreate the key
    .venv/bin/python api/scripts/setup_local_bindings.py --rotate

    # Explicit instance and key names
    .venv/bin/python api/scripts/setup_local_bindings.py \
        --instance ai-core-internal --key ar-cash-forecast-local-aicore

    # Write the file without the token/deployment check
    .venv/bin/python api/scripts/setup_local_bindings.py --skip-check

Defaults for --instance and --key come from the non-secret settings
AICORE_SERVICE_INSTANCE and AICORE_LOCAL_KEY_NAME in api/.env.
The script never prints secrets.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import dotenv_values
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

REPO_ROOT = Path(__file__).resolve().parents[2]
API_ENV_FILE = REPO_ROOT / "api" / ".env"
OUTPUT_FILE = REPO_ROOT / "vcap-local.json"

DEFAULT_INSTANCE = "ai-core-internal"
DEFAULT_KEY_NAME = "ar-cash-forecast-local-aicore"
AICORE_LABEL = "aicore"

console = Console()


class SetupError(RuntimeError):
    """A failure with a message that is safe to print (no secrets)."""


# --- cf CLI helpers ------------------------------------------------------------


def run_cf(args: List[str]) -> str:
    """Run a cf CLI command and return its stdout.

    Args:
        args: Arguments after ``cf``.

    Returns:
        The command's standard output.

    Raises:
        SetupError: If the command fails. Only the command name and stderr
            are reported (``cf curl`` output, which may hold secrets, is not).
    """
    result = subprocess.run(["cf", *args], capture_output=True, text=True)
    if result.returncode != 0:
        detail = (result.stderr or "").strip() or (result.stdout or "").strip()[:300]
        raise SetupError(f"'cf {args[0]}' failed: {detail}")
    return result.stdout


def cf_curl(path: str) -> Dict[str, Any]:
    """Call the Cloud Controller v3 API through ``cf curl`` and parse JSON.

    Args:
        path: API path, e.g. ``/v3/service_instances?names=x``.

    Returns:
        The parsed JSON document.

    Raises:
        SetupError: On CLI failure, invalid JSON, or an API ``errors`` payload.
    """
    output = run_cf(["curl", path])
    try:
        document = json.loads(output)
    except json.JSONDecodeError:
        raise SetupError(f"Unexpected non-JSON answer from cf curl {path.split('?')[0]}") from None
    if isinstance(document, dict) and document.get("errors"):
        first = document["errors"][0]
        raise SetupError(f"Cloud Controller error on {path.split('?')[0]}: {first.get('detail')}")
    return document


def check_cf_target() -> str:
    """Confirm the cf CLI is installed and logged in; return 'org / space'."""
    if shutil.which("cf") is None:
        raise SetupError("The cf CLI is not installed or not on PATH")
    output = run_cf(["target"])
    fields = {}
    for line in output.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip().lower()] = value.strip()
    if not fields.get("org") or not fields.get("space"):
        raise SetupError("No org/space targeted; run 'cf login' and 'cf target -o <org> -s <space>'")
    return f"{fields['org']} / {fields['space']}"


def find_instance(name: str) -> Dict[str, Any]:
    """Look up a service instance and its offering label, plan and tags.

    Args:
        name: Service instance name in the targeted space.

    Returns:
        ``{"guid", "type", "label", "plan", "tags"}``.

    Raises:
        SetupError: If the instance does not exist or is not AI Core.
    """
    found = cf_curl(f"/v3/service_instances?names={name}").get("resources") or []
    if not found:
        raise SetupError(f"Service instance '{name}' not found in the targeted space")
    instance = found[0]
    info: Dict[str, Any] = {
        "guid": instance["guid"],
        "type": instance.get("type"),
        "tags": list(instance.get("tags") or []),
        "label": "user-provided",
        "plan": None,
    }
    if instance.get("type") == "managed":
        plan_guid = instance["relationships"]["service_plan"]["data"]["guid"]
        plan = cf_curl(f"/v3/service_plans/{plan_guid}")
        offering_guid = plan["relationships"]["service_offering"]["data"]["guid"]
        offering = cf_curl(f"/v3/service_offerings/{offering_guid}")
        info["label"] = offering.get("name")
        info["plan"] = plan.get("name")
        info["tags"] = list(offering.get("tags") or []) + info["tags"]
        if info["label"] != AICORE_LABEL:
            raise SetupError(f"Instance '{name}' is a '{info['label']}' service, not '{AICORE_LABEL}'")
    elif AICORE_LABEL not in info["tags"]:
        raise SetupError(f"User-provided instance '{name}' must carry the tag '{AICORE_LABEL}'")
    return info


def find_key(instance_guid: str, key_name: str) -> Optional[str]:
    """Return the GUID of the named service key on the instance, or None."""
    found = cf_curl(
        f"/v3/service_credential_bindings?type=key&service_instance_guids={instance_guid}&names={key_name}"
    ).get("resources") or []
    return found[0]["guid"] if found else None


def read_credentials(instance: Dict[str, Any], instance_name: str, key_name: str, rotate: bool) -> Dict[str, Any]:
    """Create/reuse the service key (managed) or read UPS credentials.

    Args:
        instance: Result of ``find_instance``.
        instance_name: Service instance name.
        key_name: Service key name to create or reuse.
        rotate: Delete and recreate an existing key first.

    Returns:
        The credentials object.
    """
    if instance["type"] != "managed":
        return cf_curl(f"/v3/service_instances/{instance['guid']}/credentials")

    key_guid = find_key(instance["guid"], key_name)
    if key_guid and rotate:
        run_cf(["delete-service-key", instance_name, key_name, "-f", "--wait"])
        key_guid = None
    if not key_guid:
        run_cf(["create-service-key", instance_name, key_name, "--wait"])
        key_guid = find_key(instance["guid"], key_name)
        if not key_guid:
            raise SetupError(f"Service key '{key_name}' was not found after creation")
    details = cf_curl(f"/v3/service_credential_bindings/{key_guid}/details")
    credentials = details.get("credentials")
    if not isinstance(credentials, dict):
        raise SetupError(f"Service key '{key_name}' returned no credentials")
    return credentials


# --- output --------------------------------------------------------------------


def build_document(instance: Dict[str, Any], instance_name: str, credentials: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap credentials in the same shape Cloud Foundry uses in VCAP_SERVICES."""
    entry = {
        "label": instance["label"],
        "plan": instance["plan"],
        "tags": instance["tags"],
        "name": AICORE_LABEL,
        "binding_name": AICORE_LABEL,
        "instance_name": instance_name,
        "credentials": credentials,
    }
    return {"VCAP_SERVICES": {instance["label"]: [entry]}}


def write_private(path: Path, document: Dict[str, Any]) -> None:
    """Write JSON atomically with owner-only permissions (0600)."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def verify_credentials(resource_group: str) -> List[str]:
    """Request a token with the written binding and list RUNNING deployments.

    Uses the API's own binding reader, so this checks exactly what the app
    will use.

    Args:
        resource_group: AI Core resource group for the deployment listing.

    Returns:
        ``"<model> <version>"`` strings of the RUNNING deployments.
    """
    sys.path.insert(0, str(REPO_ROOT / "api"))
    os.environ.pop("VCAP_SERVICES", None)
    os.environ["AICORE_RESOURCE_GROUP"] = resource_group
    from app.integrations.local_bindings import load_local_bindings
    from app.integrations.service_bindings import get_aicore_credentials

    load_local_bindings(OUTPUT_FILE)
    creds = get_aicore_credentials()
    token = requests.post(
        creds.auth_url,
        data={"grant_type": "client_credentials"},
        auth=(creds.client_id, creds.client_secret),
        timeout=30,
    )
    if token.status_code != 200:
        raise SetupError(f"Token request rejected (HTTP {token.status_code}); try --rotate")
    deployments = requests.get(
        f"{creds.base_url}/lm/deployments",
        params={"status": "RUNNING"},
        headers={
            "Authorization": f"Bearer {token.json()['access_token']}",
            "AI-Resource-Group": creds.resource_group,
        },
        timeout=30,
    )
    if deployments.status_code != 200:
        raise SetupError(f"Deployment listing failed (HTTP {deployments.status_code})")
    names = []
    for item in deployments.json().get("resources", []):
        model = (((item.get("details") or {}).get("resources") or {}).get("backend_details") or {}).get("model") or {}
        names.append(f"{model.get('name', '?')} {model.get('version', '')}".strip())
    return names


# --- CLI -----------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse CLI flags, with defaults from the non-secret api/.env settings."""
    settings = dotenv_values(API_ENV_FILE) if API_ENV_FILE.is_file() else {}
    parser = argparse.ArgumentParser(description="Write vcap-local.json from the AI Core service instance.")
    parser.add_argument("--instance", default=settings.get("AICORE_SERVICE_INSTANCE") or DEFAULT_INSTANCE,
                        help="AI Core service instance name (default: %(default)s)")
    parser.add_argument("--key", default=settings.get("AICORE_LOCAL_KEY_NAME") or DEFAULT_KEY_NAME,
                        help="Service key used for local runs (default: %(default)s)")
    parser.add_argument("--resource-group", default=settings.get("AICORE_RESOURCE_GROUP") or "default",
                        help="Resource group for the verification call (default: %(default)s)")
    parser.add_argument("--rotate", action="store_true", help="Delete and recreate the service key")
    parser.add_argument("--skip-check", action="store_true", help="Skip the token/deployment check")
    return parser.parse_args()


def main() -> int:
    """Run the setup steps with a progress display; return the exit code."""
    args = parse_args()
    steps = 5 if args.skip_check else 6
    try:
        with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
            task = progress.add_task("Checking cf login", total=steps)
            target = check_cf_target()
            progress.console.print(f"cf target: {target}")
            progress.advance(task)

            progress.update(task, description=f"Looking up instance '{args.instance}'")
            instance = find_instance(args.instance)
            progress.console.print(f"instance: {args.instance} ({instance['label']}, plan {instance['plan']})")
            progress.advance(task)

            action = "Recreating" if args.rotate else "Creating or reusing"
            progress.update(task, description=f"{action} service key '{args.key}'")
            credentials = read_credentials(instance, args.instance, args.key, args.rotate)
            progress.console.print(f"client id: {str(credentials.get('clientid', ''))[:12]}...")
            progress.advance(task)

            progress.update(task, description="Building binding document")
            document = build_document(instance, args.instance, credentials)
            progress.advance(task)

            progress.update(task, description=f"Writing {OUTPUT_FILE.name}")
            write_private(OUTPUT_FILE, document)
            progress.console.print(f"wrote: {OUTPUT_FILE} (mode 0600, gitignored)")
            progress.advance(task)

            if not args.skip_check:
                progress.update(task, description="Verifying token and deployments")
                models = verify_credentials(args.resource_group)
                progress.console.print(f"token: OK; RUNNING deployments in '{args.resource_group}': {len(models)}")
                for name in models:
                    progress.console.print(f"  - {name}")
                progress.advance(task)
    except SetupError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1
    console.print("[green]Done.[/green] Restart the API to pick up the new binding.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
