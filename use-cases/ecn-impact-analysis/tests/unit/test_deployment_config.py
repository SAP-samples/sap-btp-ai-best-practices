"""Static checks of the Cloud Foundry deployment files (no CF access needed).

They guard the credential model described in docs/service-bindings.md:

* no credential variable name appears in ``deploy.sh`` or the manifests, so
  secrets can never be pushed with ``cf push`` / ``cf set-env`` again;
* the API app binds every service of ``services.json`` it needs (AI Core with
  ``binding_name: aicore``, HANA, Cloud Logging);
* no shared API key remains anywhere in the deploy script, the manifests or
  the UI client (docs/user-authentication.md), and the private deployment
  validates XSUAA tokens through the Application Router;
* each manifest binds exactly the services scoped to its deployment and the
  public showcase (docs/public-access.md) runs without XSUAA, with the proxy
  credential and one router instance, next to the private apps.

Run:
    PYTHONPATH=api .venv/bin/python -m pytest -q tests/unit/test_deployment_config.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Former secret variables that must never come back into deploy files.
CREDENTIAL_NAMES = (
    "AICORE_AUTH_URL",
    "AICORE_CLIENT_ID",
    "AICORE_CLIENT_SECRET",
    "AICORE_BASE_URL",
    "HANA_ADDRESS",
    "HANA_PORT",
    "HANA_USER",
    "HANA_PASSWORD",
    "HANA_ENCRYPT",
)


def load_manifest(name: str = "manifest.yaml") -> dict:
    """Parse one manifest file of the repository root.

    Args:
        name: Manifest file name.

    Returns:
        Parsed manifest document.
    """
    return yaml.safe_load((REPO_ROOT / name).read_text(encoding="utf-8"))


def bound_service_names(app: dict) -> dict[str, str | None]:
    """Return the bound instance names of one manifest app with their binding names.

    Args:
        app: One ``applications`` entry.

    Returns:
        Mapping instance name -> ``binding_name`` (None when not set).
    """
    result: dict[str, str | None] = {}
    for service in app.get("services") or []:
        if isinstance(service, str):
            result[service] = None
        else:
            result[service["name"]] = service.get("binding_name")
    return result


def services_config() -> dict:
    """Return the ``services`` section of services.json."""
    return json.loads((REPO_ROOT / "services.json").read_text(encoding="utf-8"))["services"]


def test_no_credential_variables_in_deploy_files() -> None:
    """deploy.sh and the manifest name no former credential variable."""
    for name in ("deploy.sh", "manifest.yaml", "manifest-public.yaml"):
        content = (REPO_ROOT / name).read_text(encoding="utf-8")
        for variable in CREDENTIAL_NAMES:
            assert not re.search(rf"\b{variable}\b", content), f"{variable} found in {name}"


def test_api_binds_ai_core_hana_and_logging() -> None:
    """The API app binds AI Core (binding_name aicore), HANA and Cloud Logging."""
    services = services_config()
    api = next(app for app in load_manifest()["applications"] if app["path"] == "api")
    bound = bound_service_names(api)
    assert bound[services["aicore"]["name"]] == "aicore"
    assert services["hana"]["name"] in bound
    assert services["cloud-logging"]["name"] in bound


def test_local_bindings_files_are_ignored() -> None:
    """vcap-local.json is never committed nor uploaded with cf push."""
    for name in (".gitignore", ".cfignore", "api/.cfignore"):
        assert "vcap-local.json" in (REPO_ROOT / name).read_text(encoding="utf-8"), name


# Shared-key remnants that must never come back (old X-API-Key scheme).
SHARED_KEY_PATTERN = re.compile(r"api_key|X-API-Key|VITE_[A-Z_]*KEY|\bAPI_KEY\b", re.IGNORECASE)


def test_no_shared_api_key_in_deploy_files_or_ui_client() -> None:
    """No API key generation, variable or header is left in deploy files or the UI client."""
    for name in ("deploy.sh", "manifest.yaml", "manifest-public.yaml", "ui/src/services/api.js", "ui/.env.example", "api/.env.example"):
        path = REPO_ROOT / name
        if path.exists():
            assert not SHARED_KEY_PATTERN.search(path.read_text(encoding="utf-8")), name


def test_private_deployment_signs_users_in_through_the_approuter() -> None:
    """API validates XSUAA tokens; the approuter forwards them to the API route."""
    apps = load_manifest()["applications"]
    api = next(app for app in apps if app["path"] == "api")
    ui = next(app for app in apps if app["path"] == "approuter")
    xsuaa = services_config()["xsuaa"]["name"]
    assert api["env"]["AUTH_MODE"] == "xsuaa"
    assert api["env"]["APP_ENV"] == "production"
    assert xsuaa in bound_service_names(api)
    assert xsuaa in bound_service_names(ui)
    assert ui["env"]["XS_APP_CONFIG"] == "xs-app.json"
    destinations = json.loads(ui["env"]["destinations"])
    routes = json.loads((REPO_ROOT / "approuter" / "xs-app.json").read_text(encoding="utf-8"))["routes"]
    api_route = next(route for route in routes if route.get("destination"))
    assert [d["name"] for d in destinations] == [api_route["destination"]]
    assert destinations[0]["forwardAuthToken"] is True
    assert destinations[0]["url"] == f"https://{api['routes'][0]['route']}"


def test_xs_security_declares_the_user_role_collection() -> None:
    """xs-security.json grants $XSAPPNAME.User through the documented Role Collection."""
    security = json.loads((REPO_ROOT / "xs-security.json").read_text(encoding="utf-8"))
    assert [scope["name"] for scope in security["scopes"]] == ["$XSAPPNAME.User"]
    assert [rc["name"] for rc in security["role-collections"]] == ["ecn-impact-analysis-dashboard_User"]
    assert security["oauth2-configuration"]["redirect-uris"] == ["https://*.cfapps.eu10-005.hana.ondemand.com/**"]



def expected_api_services(deployment: str) -> set[str]:
    """Return the services.json instances the API app of one deployment must bind.

    Args:
        deployment: ``"private"`` or ``"public"``.

    Returns:
        Instance names whose ``deployments`` include the target (missing = both).
    """
    return {
        entry["name"]
        for entry in services_config().values()
        if deployment in entry.get("deployments", ["private", "public"])
    }


def test_each_manifest_binds_exactly_its_deployment_services() -> None:
    """Private binds XSUAA and never the proxy credential; public the reverse."""
    for name, deployment in (("manifest.yaml", "private"), ("manifest-public.yaml", "public")):
        apps = load_manifest(name)["applications"]
        api = next(app for app in apps if app["path"] == "api")
        assert set(bound_service_names(api)) == expected_api_services(deployment), name


def test_public_manifest_is_an_open_showcase_without_xsuaa() -> None:
    """Public apps: AUTH_MODE=public, proxy binding on both, one router instance."""
    services = services_config()
    proxy, xsuaa = services["public-proxy"]["name"], services["xsuaa"]["name"]
    apps = load_manifest("manifest-public.yaml")["applications"]
    api = next(app for app in apps if app["path"] == "api")
    ui = next(app for app in apps if app["path"] == "approuter")
    assert api["env"]["AUTH_MODE"] == "public"
    assert api["env"]["APP_ENV"] == "production"
    for app in (api, ui):
        assert proxy in bound_service_names(app)
        assert xsuaa not in bound_service_names(app)
    assert ui["instances"] == 1
    assert ui["env"]["XS_APP_CONFIG"] == "xs-app.public.json"
    ui_origin = f"https://{ui['routes'][0]['route']}"
    assert ui["env"]["PUBLIC_UI_ORIGIN"] == ui_origin
    assert api["env"]["ALLOWED_ORIGIN"] == ui_origin
    destinations = json.loads(ui["env"]["destinations"])
    assert len(destinations) == 1
    assert destinations[0]["forwardAuthToken"] is False
    assert destinations[0]["url"] == f"https://{api['routes'][0]['route']}"


def test_public_keeps_the_original_names_and_private_gets_its_own() -> None:
    """Both deployments can run side by side: no shared app name or route."""
    def names_and_routes(manifest: str) -> set[str]:
        apps = load_manifest(manifest)["applications"]
        return {app["name"] for app in apps} | {route["route"] for app in apps for route in app["routes"]}

    public = names_and_routes("manifest-public.yaml")
    private = names_and_routes("manifest.yaml")
    assert public.isdisjoint(private)
    assert {"ecn-impact-analysis-dashboard-new", "ecn-impact-analysis-dashboard-api-new"} <= public
