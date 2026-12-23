from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "api"


VERSIONED_REQUIREMENT_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+(?:\[[A-Za-z0-9_,.-]+\])?(?:==|>=)[^=<>!~]+$")
REQUIREMENT_NAME_PATTERN = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[A-Za-z0-9_,.-]+\])?(?:==|>=)")


def installable_requirement_lines() -> list[str]:
    """Return installable API requirement lines without comments or blanks.

    Returns:
        Requirement lines from the API deployment requirements file.
    """
    return [
        line.strip()
        for line in (API_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith(("#", "-"))
    ]


def constraint_lines() -> list[str]:
    """Return API deployment constraint lines without comments or blanks.

    Returns:
        Constraint lines from the API deployment constraints file.
    """
    return [
        line.strip()
        for line in (API_DIR / "constraints.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def requirement_names() -> set[str]:
    """Return normalized package names from installable API requirements.

    Returns:
        Lowercase package names without extras or version operators.
    """
    names = set()
    for line in installable_requirement_lines():
        match = REQUIREMENT_NAME_PATTERN.match(line)
        if match:
            names.add(match.group(1).lower())
    return names


class DeploymentConfigurationTests(unittest.TestCase):
    """Regression tests for Cloud Foundry deployment configuration."""

    def test_api_runtime_matches_local_python_minor_version(self) -> None:
        """Verify the API app requests the Python minor version used locally.

        Returns:
            None.
        """
        runtime_file = API_DIR / "runtime.txt"

        self.assertTrue(runtime_file.exists())
        self.assertEqual(runtime_file.read_text(encoding="utf-8").strip(), "python-3.12.x")

    def test_api_requirements_are_version_bounded_for_cf_staging(self) -> None:
        """Verify CF staging receives explicit Python dependency version bounds.

        Returns:
            None.
        """
        requirement_lines = installable_requirement_lines()

        self.assertTrue(requirement_lines)
        for line in requirement_lines:
            with self.subTest(requirement=line):
                self.assertRegex(line, VERSIONED_REQUIREMENT_PATTERN)

    def test_api_constraints_are_version_bounded_for_cf_staging(self) -> None:
        """Verify CF staging dependency constraints have explicit version bounds.

        Returns:
            None.
        """
        constraints = constraint_lines()

        self.assertTrue(constraints)
        for line in constraints:
            with self.subTest(constraint=line):
                self.assertRegex(line, VERSIONED_REQUIREMENT_PATTERN)

    def test_api_requirements_include_direct_langchain_imports(self) -> None:
        """Verify packages imported directly by the API are listed explicitly.

        Returns:
            None.
        """
        names = requirement_names()
        requirement_keys = {
            re.split(r"==|>=", line, maxsplit=1)[0].lower()
            for line in installable_requirement_lines()
        }

        self.assertIn("langchain-core", names)
        self.assertIn("langgraph", names)
        self.assertIn("sap-ai-sdk-gen", names)
        self.assertIn("sap-ai-sdk-gen[all]", requirement_keys)

    def test_manifest_routes_target_eu10_005_foundation(self) -> None:
        """Verify deployed routes default to the S/4 Connectivity foundation.

        Returns:
            None.
        """
        manifest = (REPO_ROOT / "manifest.yaml").read_text(encoding="utf-8")

        public_manifest = (REPO_ROOT / "manifest-public.yaml").read_text(encoding="utf-8")
        self.assertIn("email-price-classifier-private-api.cfapps.eu10-005.hana.ondemand.com", manifest)
        self.assertIn("email-price-classifier-private.cfapps.eu10-005.hana.ondemand.com", manifest)
        self.assertIn("email-price-classifier-api.cfapps.eu10-005.hana.ondemand.com", public_manifest)
        self.assertIn("email-price-classifier.cfapps.eu10-005.hana.ondemand.com", public_manifest)
        self.assertNotIn("email-price-classifier-api.cfapps.eu10-004.hana.ondemand.com", manifest)

    def test_deploy_script_never_copies_credentials_with_cf_set_env(self) -> None:
        """Verify deploy.sh copies no credential to CF; bindings provide them.

        Returns:
            None.
        """
        deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

        for secret_name in (
            "HANA_PASSWORD",
            "HANA_USER",
            "AICORE_CLIENT_SECRET",
            "DESTINATION_CLIENT_SECRET",
            "CONNECTIVITY_CLIENT_SECRET",
            "S4_PASSWORD",
            "S4_USERNAME",
        ):
            with self.subTest(secret=secret_name):
                self.assertNotIn(secret_name, deploy_script)
        self.assertNotRegex(deploy_script, r"(?m)^API_RUNTIME_ENV_VARS=\(")
        self.assertIn('cf push -f "$MANIFEST_FILE" --redact-env', deploy_script)
        self.assertIn("NON_SECRET_SETTINGS=(", deploy_script)

    def test_manifest_binds_every_service_listed_in_services_json(self) -> None:
        """Verify manifest.yaml binds the same instances that services.json names.

        Returns:
            None.
        """
        manifest = (REPO_ROOT / "manifest.yaml").read_text(encoding="utf-8")
        services = json.loads((REPO_ROOT / "services.json").read_text(encoding="utf-8"))["services"]

        for kind, entry in services.items():
            if "private" not in entry.get("deployments", ["private", "public"]):
                continue
            with self.subTest(kind=kind):
                self.assertIn(f'"{entry["name"]}"', manifest)
        self.assertNotIn("public-proxy", manifest)
        self.assertIn("binding_name: aicore", manifest)
        self.assertIn("S4_CONNECTIVITY_MODE: btp", manifest)
        self.assertNotRegex(manifest, r"HANA_|AICORE_CLIENT|DESTINATION_CLIENT|CONNECTIVITY_CLIENT")

    def test_deploy_script_guards_expected_cf_foundation(self) -> None:
        """Verify deploy.sh fails fast when targeted to the old foundation.

        Returns:
            None.
        """
        deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

        self.assertIn("cf target", deploy_script)
        self.assertIn("api.cf.eu10-005.hana.ondemand.com", deploy_script)
        self.assertIn("Expected Cloud Foundry API endpoint", deploy_script)

    def test_deploy_script_cf_target_parser_preserves_https_endpoint(self) -> None:
        """Verify deploy.sh parses the complete HTTPS endpoint from cf target.

        Returns:
            None.
        """
        deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

        self.assertIn("extract_cf_api_endpoint()", deploy_script)
        self.assertIn("sed -n 's/^API endpoint:[[:space:]]*//p'", deploy_script)
        self.assertNotIn("awk -F': *'", deploy_script)

    def test_deploy_script_loads_dotenv_without_shell_sourcing_secrets(self) -> None:
        """Verify deploy.sh does not reinterpret secrets through the shell.

        Returns:
            None.
        """
        deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

        self.assertIn("load_api_env_from_dotenv()", deploy_script)
        self.assertIn("dotenv_values", deploy_script)
        self.assertIn("shlex.quote", deploy_script)
        self.assertNotIn("source \"$API_ENV_FILE\"", deploy_script)

    def test_api_binds_cloud_logging_in_manifest(self) -> None:
        """Verify Cloud Logging is bound declaratively instead of cf bind-service.

        Returns:
            None.
        """
        manifest = (REPO_ROOT / "manifest.yaml").read_text(encoding="utf-8")
        deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

        self.assertIn('- "Cloud Logging"', manifest)
        self.assertNotIn("cf bind-service", deploy_script)

    def test_deploy_script_syncs_optional_log_user_hash_salt(self) -> None:
        """Verify LOG_USER_HASH_SALT is optional but synchronized when present.

        Returns:
            None.
        """
        deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

        self.assertIn("OPTIONAL_API_RUNTIME_ENV_VARS", deploy_script)
        self.assertIn("LOG_USER_HASH_SALT", deploy_script)
        self.assertNotIn("require_env_var \"LOG_USER_HASH_SALT\"", deploy_script)


    def test_no_shared_api_key_in_deployment_or_ui(self) -> None:
        """Verify no shared API key is generated, deployed, or compiled into the UI.

        Returns:
            None.
        """
        checked_files = [
            REPO_ROOT / "deploy.sh",
            REPO_ROOT / "manifest.yaml",
            REPO_ROOT / "manifest-public.yaml",
            REPO_ROOT / "ui" / "src" / "services" / "api.js",
            REPO_ROOT / "ui" / ".env.example",
            REPO_ROOT / "api" / "app" / "security.py",
        ]
        for path in checked_files:
            content = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertNotRegex(content, r"(?i)x-api-key|api_key|VITE_API_KEY|openssl rand")

    def test_ui_is_served_by_approuter_with_xsuaa(self) -> None:
        """Verify the UI app is the Application Router bound to XSUAA.

        Returns:
            None.
        """
        manifest = (REPO_ROOT / "manifest.yaml").read_text(encoding="utf-8")
        deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

        self.assertIn("path: approuter", manifest)
        self.assertIn('"forwardAuthToken": true', manifest)
        self.assertIn("AUTH_MODE: xsuaa", manifest)
        self.assertGreaterEqual(manifest.count('"email-price-classifier-xsuaa"'), 2)
        self.assertIn('VITE_DEPLOY_TARGET="$DEPLOY_TARGET" VITE_API_BASE_URL="" npm run build', deploy_script)
        self.assertIn("XS_APP_CONFIG: xs-app.json", manifest)
        self.assertIn('cp -R "$UI_DIR/dist" "$APPROUTER_DIR/resources"', deploy_script)
        self.assertIn("xs-security.json", deploy_script)


def manifest_apps(path: Path) -> dict[str, dict]:
    """Parse a CF manifest and return its applications by name.

    Args:
        path: Manifest file.

    Returns:
        Mapping of application name to its manifest entry.
    """
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {app["name"]: app for app in document["applications"]}


def service_names(app: dict) -> list[str]:
    """Return the service instance names bound by one manifest application."""
    return [entry["name"] if isinstance(entry, dict) else entry for entry in app.get("services", [])]


class PublicDeploymentConfigurationTests(unittest.TestCase):
    """manifest-public.yaml and ./deploy.sh public (docs/public-access.md)."""

    def setUp(self) -> None:
        self.private = manifest_apps(REPO_ROOT / "manifest.yaml")
        self.public = manifest_apps(REPO_ROOT / "manifest-public.yaml")
        self.deploy_script = (REPO_ROOT / "deploy.sh").read_text(encoding="utf-8")

    def test_public_apps_coexist_with_private_apps(self) -> None:
        self.assertEqual(set(self.public), {"email-price-classifier-api", "email-price-classifier-ui"})
        self.assertEqual(set(self.private), {"email-price-classifier-private-api", "email-price-classifier-private-ui"})
        self.assertFalse(set(self.public) & set(self.private))
        public_routes = {route["route"] for app in self.public.values() for route in app["routes"]}
        private_routes = {route["route"] for app in self.private.values() for route in app["routes"]}
        self.assertFalse(public_routes & private_routes)
        self.assertIn("email-price-classifier.cfapps.eu10-005.hana.ondemand.com", public_routes)
        self.assertTrue(all(route.startswith("email-price-classifier-private") for route in private_routes))

    def test_public_api_has_no_xsuaa_and_runs_in_public_mode(self) -> None:
        api = self.public["email-price-classifier-api"]
        self.assertEqual(api["env"]["AUTH_MODE"], "public")
        self.assertEqual(api["env"]["APP_ENV"], "production")
        self.assertNotIn("email-price-classifier-xsuaa", service_names(api))
        self.assertIn("email-price-classifier-public-proxy", service_names(api))
        self.assertEqual(api["health-check-http-endpoint"], "/api/health")

    def test_public_api_shares_every_other_binding_with_private_api(self) -> None:
        private_api = set(service_names(self.private["email-price-classifier-private-api"])) - {"email-price-classifier-xsuaa"}
        public_api = set(service_names(self.public["email-price-classifier-api"])) - {
            "email-price-classifier-public-proxy"
        }
        self.assertEqual(public_api, private_api)
        self.assertEqual(
            set(self.public["email-price-classifier-api"]["env"]) - {"AUTH_MODE"},
            set(self.private["email-price-classifier-private-api"]["env"]) - {"AUTH_MODE"},
        )

    def test_public_ui_uses_public_routes_and_forwards_no_user_token(self) -> None:
        ui = self.public["email-price-classifier-ui"]
        self.assertEqual(ui["path"], "approuter")
        self.assertEqual(ui["instances"], 1)
        self.assertEqual(ui["env"]["XS_APP_CONFIG"], "xs-app.public.json")
        self.assertEqual(service_names(ui), ["email-price-classifier-public-proxy"])
        destinations = json.loads(ui["env"]["destinations"])
        self.assertEqual(destinations[0]["forwardAuthToken"], False)
        self.assertEqual(destinations[0]["name"], "email-price-classifier-api")

    def test_services_json_scopes_xsuaa_and_proxy_to_their_deployment(self) -> None:
        services = json.loads((REPO_ROOT / "services.json").read_text(encoding="utf-8"))["services"]
        self.assertEqual(services["xsuaa"]["deployments"], ["private"])
        proxy = services["public-proxy"]
        self.assertEqual(proxy["deployments"], ["public"])
        self.assertEqual(proxy["label"], "user-provided")
        self.assertFalse(proxy["local"])
        self.assertEqual(proxy["tags"], ["email-price-classifier-public-proxy"])

    def test_deploy_script_selects_manifest_and_confirms_public(self) -> None:
        self.assertIn('DEPLOY_TARGET="private"', self.deploy_script)
        self.assertIn('MANIFEST_FILE="$SCRIPT_DIR/manifest-public.yaml"', self.deploy_script)
        self.assertIn('cf push -f "$MANIFEST_FILE" --redact-env', self.deploy_script)
        self.assertIn("confirm_public_deployment", self.deploy_script)
        self.assertIn("setup_local_bindings.py\" public-proxy", self.deploy_script)
        self.assertIn("verify_public_deployment", self.deploy_script)
        self.assertNotRegex(self.deploy_script, r"proxy_token|token_hex")

    def test_deploy_script_rejects_unknown_targets(self) -> None:
        result = subprocess.run(
            ["bash", str(REPO_ROOT / "deploy.sh"), "staging"], capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Usage", result.stderr)

if __name__ == "__main__":
    unittest.main()
