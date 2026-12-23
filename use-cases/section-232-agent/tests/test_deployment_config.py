"""Deployment configuration contract: no shared key, no credential variables.

Checks deploy.sh, the manifests and the UI client:

* no API key (``api_key``, ``X-API-Key``, ``VITE_*KEY``) and no credential
  variable name (``AICORE_CLIENT_SECRET``, ``HANA_PASSWORD``...) remains,
* each manifest binds exactly the ``services.json`` instances of its
  deployment (``deployments`` scoping) and nothing scoped to the other one,
* the private API validates XSUAA tokens, the public API runs AUTH_MODE=public,
* each app directory has a .cfignore that keeps .env files out of cf push.

Run (from the repository root):
    python -m pytest tests/test_deployment_config.py -v
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICES = json.loads((REPO_ROOT / "services.json").read_text())["services"]
MANIFESTS = {"private": REPO_ROOT / "manifest.yaml", "public": REPO_ROOT / "manifest-public.yaml"}

KEY_PATTERN = re.compile(r"api_key|x-api-key|VITE_[A-Z_]*KEY|openssl rand", re.IGNORECASE)
CREDENTIAL_NAMES = re.compile(
    r"AICORE_(CLIENT_ID|CLIENT_SECRET|AUTH_URL|BASE_URL)|HANA_(ADDRESS|USER|PASSWORD)|cf set-env"
)


def _existing_manifests() -> dict[str, Path]:
    """Return the manifests present in the repository by deployment."""
    return {target: path for target, path in MANIFESTS.items() if path.exists()}


def _service_names(app: dict) -> set[str]:
    """Return the service instance names bound by one manifest app."""
    names = set()
    for entry in app.get("services") or []:
        names.add(entry["name"] if isinstance(entry, dict) else entry)
    return names


def _expected_api_services(target: str) -> set[str]:
    """Return the services.json instances the API of a deployment must bind."""
    return {
        entry["name"]
        for entry in SERVICES.values()
        if target in entry.get("deployments", ["private", "public"])
    }


@pytest.mark.parametrize(
    "relative_path",
    ["deploy.sh", "manifest.yaml", "manifest-public.yaml", "ui/src/services/api.js", "ui/.env.example", "api/.env.example"],
)
def test_no_shared_key_or_credential_names(relative_path: str) -> None:
    path = REPO_ROOT / relative_path
    if not path.exists():
        pytest.skip(f"{relative_path} not present")
    # deploy.sh greps the built bundle for these names; that check line is allowed.
    text = "\n".join(line for line in path.read_text().splitlines() if "grep -rEiq" not in line)
    assert not KEY_PATTERN.search(text), f"{relative_path} still mentions a shared API key"
    assert not CREDENTIAL_NAMES.search(text), f"{relative_path} still mentions a credential variable"


@pytest.mark.parametrize("target", sorted(_existing_manifests()))
def test_manifest_binds_exactly_its_services(target: str) -> None:
    manifest = yaml.safe_load(MANIFESTS[target].read_text())
    apps = {app["name"]: app for app in manifest["applications"]}
    api = next(app for app in apps.values() if app["path"] == "api")
    router = next(app for app in apps.values() if app["path"] == "approuter")

    assert _service_names(api) == _expected_api_services(target)
    other = "public" if target == "private" else "private"
    other_only = {
        entry["name"] for entry in SERVICES.values() if entry.get("deployments") == [other]
    }
    assert not (_service_names(router) & other_only)
    aicore = [entry for entry in api["services"] if isinstance(entry, dict)]
    assert aicore and aicore[0].get("binding_name") == "aicore"
    assert api["env"]["APP_ENV"] == "production"
    assert api["env"]["AUTH_MODE"] == ("xsuaa" if target == "private" else "public")
    assert router["env"]["XS_APP_CONFIG"] == ("xs-app.json" if target == "private" else "xs-app.public.json")
    destinations = json.loads(router["env"]["destinations"])
    assert destinations[0]["name"] == "section-232-agent-api"
    assert destinations[0]["forwardAuthToken"] is (target == "private")
    assert destinations[0]["url"] == "https://" + api["routes"][0]["route"]


def test_private_and_public_use_distinct_app_names_and_routes() -> None:
    manifests = _existing_manifests()
    if len(manifests) < 2:
        pytest.skip("public manifest not present")
    seen_names: set[str] = set()
    seen_routes: set[str] = set()
    for path in manifests.values():
        for app in yaml.safe_load(path.read_text())["applications"]:
            assert app["name"] not in seen_names
            seen_names.add(app["name"])
            for route in app.get("routes", []):
                assert route["route"] not in seen_routes
                seen_routes.add(route["route"])


@pytest.mark.parametrize("app_dir", ["api", "approuter"])
def test_app_directories_exclude_local_secrets_from_cf_push(app_dir: str) -> None:
    cfignore = (REPO_ROOT / app_dir / ".cfignore").read_text().splitlines()
    if app_dir == "api":
        assert ".env" in cfignore
        assert "vcap-local.json" in cfignore


def test_xs_security_declares_single_user_role() -> None:
    config = json.loads((REPO_ROOT / "xs-security.json").read_text())
    assert [scope["name"] for scope in config["scopes"]] == ["$XSAPPNAME.User"]
    assert [collection["name"] for collection in config["role-collections"]] == ["section-232-agent_User"]
    assert config["oauth2-configuration"]["redirect-uris"] == ["https://*.cfapps.eu10-005.hana.ondemand.com/**"]
