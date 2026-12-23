"""Deployment contract: manifests, deploy script and UI client.

Checks, without Cloud Foundry:

* No shared API key and no credential variable remains in the deploy
  scripts, the two manifests or the UI client.
* Each manifest binds exactly the services.json instances of its deployment
  (XSUAA only private, the proxy credential only public) and selects its
  Application Router routes file explicitly.
* ``./deploy.sh`` runs end to end against fake ``cf``/``npm``/``curl``/``python``
  executables in a temporary copy of the app: private syncs XSUAA and pushes
  manifest.yaml; public refuses without confirmation, then creates the proxy
  credential and pushes manifest-public.yaml.

Run:
    cd api && ../.venv/bin/python -m pytest tests/test_deployment.py -v
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

APP_ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = {"private": APP_ROOT / "manifest.yaml", "public": APP_ROOT / "manifest-public.yaml"}
DEPLOY_FILES = [APP_ROOT / "deploy.sh", APP_ROOT / "scripts" / "deploy_functions.sh"]
UI_CLIENT = APP_ROOT / "ui" / "src" / "services" / "api.js"
# Manifest variable that carries each service kind's instance name.
SERVICE_VARS = {
    "aicore": "aicore_service",
    "hana": "hana_service",
    "xsuaa": "xsuaa_service",
    "public-proxy": "public_proxy_service",
}
KEY_PATTERN = re.compile(r"api_key|x-api-key|VITE_[A-Z_]*KEY", re.IGNORECASE)
CREDENTIAL_ENV = re.compile(r"\b(HANA_(ADDRESS|PORT|USER|PASSWORD|ENCRYPT|SCHEMA)|AICORE_(AUTH_URL|CLIENT_ID|CLIENT_SECRET|BASE_URL|SERVICE_KEY))\b")


def load_manifest(target: str) -> dict:
    """Parse one manifest with a real YAML parser."""
    return yaml.safe_load(MANIFESTS[target].read_text(encoding="utf-8"))


def app_by_suffix(manifest: dict, suffix: str) -> dict:
    """Return the application whose name ends with ``suffix`` ("-api" / "-ui")."""
    matches = [app for app in manifest["applications"] if app["name"].endswith(suffix)]
    assert len(matches) == 1, suffix
    return matches[0]


def bound_vars(app: dict) -> set[str]:
    """Return the manifest variable names used in an app's services list."""
    names = set()
    for entry in app.get("services", []):
        value = entry["name"] if isinstance(entry, dict) else entry
        match = re.fullmatch(r"\(\((\w+)\)\)", value)
        assert match, f"service {value!r} must come from a deploy.sh variable"
        names.add(match.group(1))
    return names


class ManifestAndScriptContentTests(unittest.TestCase):
    """Static checks of the deployment files."""

    def test_no_shared_key_or_credential_variable_remains(self) -> None:
        for path in [*DEPLOY_FILES, *MANIFESTS.values(), UI_CLIENT]:
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertIsNone(KEY_PATTERN.search(text), "shared API key reference")
                self.assertIsNone(CREDENTIAL_ENV.search(text), "credential environment variable")
                self.assertNotIn("cf set-env", text)

    def test_routes_use_the_apps_domain_variable(self) -> None:
        """No landscape-specific domain is hardcoded; deploy.sh fills it in."""
        for target in ("private", "public"):
            for app in load_manifest(target)["applications"]:
                with self.subTest(target=target, app=app["name"]):
                    self.assertEqual(app["routes"][0]["route"], f"{app['name']}.((apps_domain))")
        xs_security = json.loads((APP_ROOT / "xs-security.json").read_text(encoding="utf-8"))
        self.assertEqual(xs_security["oauth2-configuration"]["redirect-uris"], ["https://*.__CF_APPS_DOMAIN__/**"])

    def test_manifests_bind_the_services_of_their_deployment(self) -> None:
        services = json.loads((APP_ROOT / "services.json").read_text(encoding="utf-8"))["services"]
        for target in ("private", "public"):
            expected = {
                SERVICE_VARS[kind]
                for kind, entry in services.items()
                if target in entry.get("deployments", ["private", "public"])
            }
            api = app_by_suffix(load_manifest(target), "-api")
            with self.subTest(target=target):
                self.assertEqual(bound_vars(api), expected)
        self.assertEqual(bound_vars(app_by_suffix(load_manifest("private"), "-ui")), {"xsuaa_service"})
        self.assertEqual(bound_vars(app_by_suffix(load_manifest("public"), "-ui")), {"public_proxy_service"})

    def test_auth_modes_and_router_configuration(self) -> None:
        expectations = {"private": ("xsuaa", "xs-app.json", True), "public": ("public", "xs-app.public.json", False)}
        for target, (auth_mode, routes_file, forward_token) in expectations.items():
            manifest = load_manifest(target)
            api, ui = app_by_suffix(manifest, "-api"), app_by_suffix(manifest, "-ui")
            destinations = json.loads(ui["env"]["destinations"])
            routes = json.loads((APP_ROOT / "approuter" / routes_file).read_text(encoding="utf-8"))
            api_route = next(route for route in routes["routes"] if route.get("destination"))
            with self.subTest(target=target):
                self.assertEqual(api["env"]["AUTH_MODE"], auth_mode)
                self.assertEqual(api["env"]["APP_ENV"], "production")
                self.assertEqual(ui["env"]["XS_APP_CONFIG"], routes_file)
                self.assertEqual(ui["path"], "approuter")
                self.assertEqual(destinations[0]["name"], api_route["destination"])
                self.assertEqual(destinations[0]["forwardAuthToken"], forward_token)
                self.assertEqual(destinations[0]["url"], "https://" + api["routes"][0]["route"])

    def test_router_timeouts_and_security_headers(self) -> None:
        for target in ("private", "public"):
            env = app_by_suffix(load_manifest(target), "-ui")["env"]
            headers = {name for entry in json.loads(env["httpHeaders"]) for name in entry}
            with self.subTest(target=target):
                self.assertEqual(env["INCOMING_REQUEST_TIMEOUT"], 900000)
                self.assertEqual(env["INCOMING_CONNECTION_TIMEOUT"], 900000)
                self.assertTrue({"X-Content-Type-Options", "Referrer-Policy", "Strict-Transport-Security"} <= headers)
                self.assertFalse({"authorization", "cookie", "set-cookie"} & {h.lower() for h in headers})

    def test_public_keeps_original_names_and_one_router_instance(self) -> None:
        public, private = load_manifest("public"), load_manifest("private")
        self.assertEqual(
            sorted(app["name"] for app in public["applications"]),
            ["sales-forecast-dashboard-api", "sales-forecast-dashboard-ui"],
        )
        self.assertTrue(all("-private-" in app["name"] for app in private["applications"]))
        self.assertEqual(app_by_suffix(public, "-ui")["instances"], 1)


FAKE_CF = """#!/bin/bash
echo "cf $*" >> "$FAKE_LOG"
# Domain list of a landscape: an internal, a private and one shared domain.
if [[ "$1" == "curl" ]]; then
  printf '%s' '{"resources":[{"name":"apps.internal","internal":true,"relationships":{"organization":{"data":null}}},{"name":"private.example.org","internal":false,"relationships":{"organization":{"data":{"guid":"org"}}}},{"name":"apps.example.org","internal":false,"relationships":{"organization":{"data":null}}}]}'
fi
# Log the content of a -c config file (the rendered xs-security.json).
for ((i = 1; i <= $#; i++)); do
  if [[ "${!i}" == "-c" ]]; then next=$((i + 1)); echo "config: $(cat "${!next}")" >> "$FAKE_LOG"; fi
done
exit 0
"""
FAKE_NPM = """#!/bin/bash
echo "npm $* VITE_DEPLOY_TARGET=${VITE_DEPLOY_TARGET:-} VITE_API_BASE_URL=[${VITE_API_BASE_URL-unset}]" >> "$FAKE_LOG"
if [[ "$*" == "run build" ]]; then mkdir -p dist && echo "<html></html>" > dist/index.html; fi
exit 0
"""
FAKE_CURL = """#!/bin/bash
echo "curl $*" >> "$FAKE_LOG"
if [[ "$*" == *"%{http_code}"* ]]; then printf '403'; else printf '{"user_id":"public"}'; fi
"""
FAKE_PYTHON = """#!/bin/bash
echo "python $*" >> "$FAKE_LOG"
exit 0
"""


class DeployScriptTests(unittest.TestCase):
    """Run deploy.sh with fake CLIs in a temporary copy of the app."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        root = self.tmp / "app"
        for name in ("deploy.sh", "manifest.yaml", "manifest-public.yaml", "xs-security.json"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(APP_ROOT / name, root / name)
        (root / "scripts").mkdir()
        shutil.copy2(APP_ROOT / "scripts" / "deploy_functions.sh", root / "scripts" / "deploy_functions.sh")
        (root / "scripts" / "setup_local_bindings.py").write_text("# replaced by the fake python\n")
        services = json.loads((APP_ROOT / "services.json").read_text(encoding="utf-8"))
        services["services"]["aicore"]["name"] = "test-aicore"
        (root / "services.json").write_text(json.dumps(services))
        (root / "ui").mkdir()
        (root / "approuter").mkdir()
        (root / "api").mkdir()
        (root / "api" / ".env").write_text("AICORE_RESOURCE_GROUP='rg-test'\nHANA_PASSWORD='must-not-be-read'\n")
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        for name, script in (("cf", FAKE_CF), ("npm", FAKE_NPM), ("curl", FAKE_CURL)):
            (bin_dir / name).write_text(script)
            (bin_dir / name).chmod(0o755)
        venv_python = root / ".venv" / "bin" / "python"
        venv_python.parent.mkdir(parents=True)
        venv_python.write_text(FAKE_PYTHON)
        venv_python.chmod(0o755)
        self.root = root
        self.log = self.tmp / "calls.log"
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_LOG": str(self.log)}
        for variable in ("AICORE_RESOURCE_GROUP", "AICORE_SERVICE_NAME", "CF_APPS_DOMAIN"):
            self.env.pop(variable, None)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_deploy(self, *args: str) -> subprocess.CompletedProcess:
        """Run deploy.sh without a terminal on stdin."""
        return subprocess.run(
            ["bash", str(self.root / "deploy.sh"), *args],
            env=self.env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def calls(self) -> str:
        return self.log.read_text() if self.log.exists() else ""

    def test_private_deployment_syncs_xsuaa_and_pushes_the_private_manifest(self) -> None:
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertIn("cf service sales-forecast-dashboard-xsuaa", calls)
        self.assertIn("xs-security.json", calls)
        # Redirect URIs are rendered for the detected shared domain.
        self.assertIn("https://*.apps.example.org/**", calls)
        self.assertNotIn("__CF_APPS_DOMAIN__", calls)
        push = next(line for line in calls.splitlines() if line.startswith("cf push"))
        self.assertIn("manifest.yaml --redact-env", push)
        self.assertIn("--var xsuaa_service=sales-forecast-dashboard-xsuaa", push)
        self.assertIn("--var aicore_service=test-aicore", push)
        self.assertIn("--var aicore_resource_group=rg-test", push)
        self.assertIn("--var apps_domain=apps.example.org", push)
        self.assertNotIn("public_proxy", push)
        self.assertIn("VITE_DEPLOY_TARGET=private VITE_API_BASE_URL=[]", calls)
        self.assertNotIn("must-not-be-read", calls + result.stdout + result.stderr)
        self.assertTrue((self.root / "approuter" / "resources" / "index.html").is_file())

    def test_public_deployment_requires_confirmation(self) -> None:
        result = self.run_deploy("public")
        self.assertEqual(result.returncode, 1)
        self.assertIn("WITHOUT sign-in", result.stderr)
        self.assertNotIn("cf push", self.calls())

    def test_public_deployment_creates_proxy_and_pushes_the_public_manifest(self) -> None:
        result = self.run_deploy("public", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertIn("setup_local_bindings.py public-proxy", calls)
        self.assertNotIn("xsuaa", calls)
        push = next(line for line in calls.splitlines() if line.startswith("cf push"))
        self.assertIn("manifest-public.yaml --redact-env", push)
        self.assertIn("--var public_proxy_service=sales-forecast-dashboard-public-proxy", push)
        self.assertIn("VITE_DEPLOY_TARGET=public VITE_API_BASE_URL=[]", calls)
        self.assertIn("https://sales-forecast-dashboard-api.apps.example.org/api/me", calls)

    def test_env_settings_override_domain_detection_and_aicore_name(self) -> None:
        (self.root / "api" / ".env").write_text(
            "AICORE_RESOURCE_GROUP='rg-test'\n"
            "AICORE_SERVICE_NAME=my-aicore\n"
            "CF_APPS_DOMAIN=cfapps.example.com\n"
        )
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertNotIn("cf curl", calls)
        push = next(line for line in calls.splitlines() if line.startswith("cf push"))
        self.assertIn("--var apps_domain=cfapps.example.com", push)
        self.assertIn("--var aicore_service=my-aicore", push)
        self.assertIn("https://*.cfapps.example.com/**", calls)

    def test_placeholder_service_name_stops_before_any_change(self) -> None:
        services = json.loads((self.root / "services.json").read_text())
        services["services"]["aicore"]["name"] = "__AICORE_INSTANCE__"
        (self.root / "services.json").write_text(json.dumps(services))
        result = self.run_deploy()
        self.assertEqual(result.returncode, 1)
        self.assertIn("placeholder", result.stderr)
        self.assertNotIn("cf push", self.calls())
        self.assertNotIn("create-service", self.calls())

    def test_unknown_argument_is_rejected(self) -> None:
        result = self.run_deploy("staging")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage", result.stderr)


if __name__ == "__main__":
    unittest.main()
