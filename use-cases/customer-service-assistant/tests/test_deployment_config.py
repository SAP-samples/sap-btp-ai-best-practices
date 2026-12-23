"""Deployment configuration tests: manifests, services.json and deploy.sh.

Checks that no credential is handled by the deploy script or manifests, that
each manifest binds every service instance of its deployment, and runs
deploy.sh against fake ``cf``/``npm`` commands to prove that ``api/.env`` is
parsed, never executed.

Run:
    .venv/bin/python -m pytest tests/test_deployment_config.py -v
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_SCRIPT = REPO_ROOT / "deploy.sh"
SERVICES_FILE = REPO_ROOT / "services.json"
# Kinds the deploy script creates itself, so they need not exist before a push.
CREATED_BY_DEPLOY = {"xsuaa", "public-proxy"}
CREDENTIAL_NAMES = (
    "HANA_ADDRESS",
    "HANA_USER",
    "HANA_PASSWORD",
    "AICORE_CLIENT_ID",
    "AICORE_CLIENT_SECRET",
    "AICORE_AUTH_URL",
    "AICORE_BASE_URL",
    "clientsecret",
)


def manifest_paths() -> dict[str, Path]:
    """Return the manifest file of each deployment that exists in the repo."""
    paths = {"private": REPO_ROOT / "manifest.yaml", "public": REPO_ROOT / "manifest-public.yaml"}
    return {name: path for name, path in paths.items() if path.exists()}


def bound_service_names(manifest: Path) -> set[str]:
    """Return every service instance name bound by any app of a manifest."""
    document = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    names: set[str] = set()
    for application in document["applications"]:
        for service in application.get("services", []):
            names.add(service["name"] if isinstance(service, dict) else service)
    return names


class DeploymentConfigTests(unittest.TestCase):
    """Static checks on deploy.sh, the manifests and services.json."""

    def test_no_credentials_in_deploy_script_or_manifests(self) -> None:
        """Credentials are never read, set or passed by deployment files."""
        files = [DEPLOY_SCRIPT, *manifest_paths().values()]
        for path in files:
            content = path.read_text(encoding="utf-8")
            for name in CREDENTIAL_NAMES:
                with self.subTest(file=path.name, name=name):
                    self.assertNotIn(name, content)
            with self.subTest(file=path.name, check="cf set-env"):
                self.assertNotIn("set-env", content)
        script = DEPLOY_SCRIPT.read_text(encoding="utf-8")
        self.assertNotRegex(script, r"(?m)^\s*(source|\.)\s+\"?\$API_ENV_FILE")
        self.assertIn("--redact-env", script)

    def test_manifests_bind_every_service_of_their_deployment(self) -> None:
        """Each manifest binds the services.json instances scoped to it, and none of the other one."""
        services = json.loads(SERVICES_FILE.read_text(encoding="utf-8"))["services"]
        for deployment, manifest in manifest_paths().items():
            bound = bound_service_names(manifest)
            for kind, entry in services.items():
                scoped = entry.get("deployments", ["private", "public"])
                with self.subTest(deployment=deployment, kind=kind):
                    if deployment in scoped:
                        self.assertIn(entry["name"], bound)
                    else:
                        self.assertNotIn(entry["name"], bound)

    def test_no_shared_api_key_remains(self) -> None:
        """The former shared key is gone from deploy files and the UI client."""
        files = [DEPLOY_SCRIPT, *manifest_paths().values(), REPO_ROOT / "ui" / "src" / "services" / "api.js"]
        for path in files:
            content = path.read_text(encoding="utf-8").lower()
            for marker in ("api_key", "x-api-key", "vite_api_key", "openssl rand"):
                with self.subTest(file=path.name, marker=marker):
                    self.assertNotIn(marker, content)

    def test_private_manifest_uses_xsuaa_and_the_approuter(self) -> None:
        """The private API validates JWTs and the UI app is the approuter bound to XSUAA."""
        apps = {app["name"]: app for app in yaml.safe_load((REPO_ROOT / "manifest.yaml").read_text())["applications"]}
        api = apps["shipment-document-request-agent-private-api"]
        ui = apps["shipment-document-request-agent-private-ui"]
        self.assertEqual(api["env"]["AUTH_MODE"], "xsuaa")
        self.assertEqual(ui["path"], "approuter")
        self.assertEqual(ui["env"]["XS_APP_CONFIG"], "xs-app.json")
        self.assertIn("shipment-document-request-agent-xsuaa", ui["services"])
        destinations = json.loads(ui["env"]["destinations"])
        self.assertEqual(destinations[0]["name"], "shipment-document-request-agent-api")
        self.assertTrue(destinations[0]["forwardAuthToken"])

    def test_api_app_has_cfignore_for_local_secrets(self) -> None:
        """api/.cfignore keeps api/.env and vcap-local.json out of the droplet."""
        entries = (REPO_ROOT / "api" / ".cfignore").read_text(encoding="utf-8").split()
        self.assertIn(".env", entries)
        self.assertIn("vcap-local.json", entries)


class DeployScriptRunTests(unittest.TestCase):
    """Run deploy.sh in a temporary copy with fake cf/npm/curl commands."""

    def setUp(self) -> None:
        """Copy the deployment files and create fake CLI tools."""
        self.workdir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.workdir)
        for name in ("deploy.sh", "services.json", "manifest.yaml", "manifest-public.yaml", "xs-security.json"):
            if (REPO_ROOT / name).exists():
                shutil.copy(REPO_ROOT / name, self.workdir / name)
        (self.workdir / "api").mkdir()
        (self.workdir / "ui" / "dist").mkdir(parents=True)
        (self.workdir / "ui" / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
        (self.workdir / "approuter").mkdir()
        (self.workdir / "scripts").mkdir()
        (self.workdir / "scripts" / "setup_local_bindings.py").write_text("print('fake')\n", encoding="utf-8")
        self.marker = self.workdir / "executed-marker"
        (self.workdir / "api" / ".env").write_text(
            f'FETCH_MAX_DAYS="14"\n'
            f"DOCUMENT_REQUEST_FROM_EMAIL=$(touch {self.marker})\n"
            f'HANA_PASSWORD="must-not-be-used"\n',
            encoding="utf-8",
        )
        self.bin_dir = self.workdir / "bin"
        self.bin_dir.mkdir()
        self.log = self.workdir / "calls.log"
        bodies = {
            "cf": "exit 0",
            # npm records the build target the UI is compiled for.
            "npm": f'echo "npm VITE_DEPLOY_TARGET=$VITE_DEPLOY_TARGET" >> "{self.log}"; exit 0',
            # curl answers like a correctly protected public deployment.
            "curl": 'if [[ "$*" == *http_code* ]]; then printf 403; else printf \'{"user_id":"public"}\'; fi',
        }
        for tool, body in bodies.items():
            script = self.bin_dir / tool
            script.write_text(f'#!/bin/bash\necho "{tool} $*" >> "{self.log}"\n{body}\n', encoding="utf-8")
            script.chmod(script.stat().st_mode | stat.S_IEXEC)

    def run_deploy(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run the copied deploy.sh with the fake tools first on PATH."""
        env = {**os.environ, "PATH": f"{self.bin_dir}:{os.environ['PATH']}", "PYTHON_BIN": "python3"}
        for name in ("FETCH_MAX_DAYS", "DOCUMENT_REQUEST_FROM_EMAIL", "AICORE_RESOURCE_GROUP"):
            env.pop(name, None)
        return subprocess.run(
            ["bash", str(self.workdir / "deploy.sh"), *args],
            cwd=self.workdir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            input="",
        )

    def test_env_file_is_parsed_not_executed(self) -> None:
        """A command substitution in api/.env stays a literal string."""
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.marker.exists())
        calls = self.log.read_text(encoding="utf-8")
        self.assertIn("fetch_max_days=14", calls)
        self.assertNotIn("must-not-be-used", calls)
        self.assertNotIn("set-env", calls)
        if "cf push" in calls:
            self.assertIn("--redact-env", calls)

    def test_private_is_the_default_and_syncs_xsuaa(self) -> None:
        """Without arguments the private manifest is pushed after the XSUAA sync."""
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text(encoding="utf-8")
        self.assertIn("cf update-service shipment-document-request-agent-xsuaa", calls)
        self.assertIn("npm VITE_DEPLOY_TARGET=private", calls)
        self.assertRegex(calls, r"cf push -f \S+/manifest\.yaml --redact-env")

    def test_public_requires_confirmation_without_a_terminal(self) -> None:
        """./deploy.sh public refuses to run unattended unless --yes is given."""
        result = self.run_deploy("public")
        self.assertEqual(result.returncode, 1)
        self.assertIn("pass --yes", result.stderr)
        self.assertFalse(self.log.exists() and "cf push" in self.log.read_text(encoding="utf-8"))

    def test_public_with_yes_pushes_public_manifest_and_verifies(self) -> None:
        """The public target skips XSUAA, creates the proxy credential and checks for 403."""
        result = self.run_deploy("public", "--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text(encoding="utf-8")
        self.assertNotIn("xsuaa", calls)
        self.assertIn("npm VITE_DEPLOY_TARGET=public", calls)
        self.assertRegex(calls, r"cf push -f \S+/manifest-public\.yaml --redact-env")
        self.assertIn("curl", calls)
        self.assertIn("Public URL (no sign-in)", result.stdout)

    def test_unknown_argument_is_rejected(self) -> None:
        """Only private, public and --yes are accepted."""
        result = self.run_deploy("staging")
        self.assertEqual(result.returncode, 2)
