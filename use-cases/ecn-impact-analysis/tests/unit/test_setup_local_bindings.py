"""Tests for the public-proxy command of scripts/setup_local_bindings.py.

The cf CLI is replaced by fakes, so no Cloud Foundry login is needed and no
service is created.

Run:
    PYTHONPATH=api .venv/bin/python -m pytest -q tests/unit/test_setup_local_bindings.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

# Adjust if the script lives elsewhere (repo_root/scripts/ in the usual layout).
REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("setup_local_bindings", REPO_ROOT / "scripts" / "setup_local_bindings.py")
setup_local_bindings = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup_local_bindings)

PROXY_NAME = "ecn-impact-analysis-dashboard-public-proxy"


class PublicProxyCommandTests(unittest.TestCase):
    """public-proxy creates, keeps or rotates the credential without printing it."""

    def run_command(self, instance: dict | None, rotate: bool = False) -> tuple[int, list[tuple], dict, str]:
        """Run command_public_proxy with fake cf calls.

        Args:
            instance: Existing service instance resource, or None.
            rotate: Pass --rotate.

        Returns:
            Exit code, recorded cf calls, captured credential file, stdout.
        """
        calls: list[tuple] = []
        written: dict = {}

        def fake_run_cf(*args: str) -> str:
            calls.append(args)
            if "-p" in args:
                written.update(json.loads(Path(args[args.index("-p") + 1]).read_text()))
                mode = Path(args[args.index("-p") + 1]).stat().st_mode & 0o777
                written["_mode"] = mode
            return ""

        def fake_instance(name: str, space_guid: str) -> dict:
            if instance is None:
                raise setup_local_bindings.SetupError("not found")
            return instance

        output = io.StringIO()
        with (
            patch.object(setup_local_bindings, "run_cf", fake_run_cf),
            patch.object(setup_local_bindings, "current_space_guid", lambda config: "space-guid"),
            patch.object(setup_local_bindings, "service_instance", fake_instance),
            contextlib.redirect_stdout(output),
        ):
            code = setup_local_bindings.command_public_proxy(rotate)
        return code, calls, written, output.getvalue()

    def test_creates_a_random_token_in_a_private_file_and_never_prints_it(self) -> None:
        code, calls, written, output = self.run_command(None)
        self.assertEqual(code, 0)
        self.assertEqual(calls[0][:2], ("create-user-provided-service", PROXY_NAME))
        self.assertEqual(calls[0][-2:], ("-t", PROXY_NAME))
        self.assertRegex(written["proxy_token"], r"^[a-f0-9]{64}$")
        self.assertEqual(written["_mode"], 0o600)
        self.assertNotIn(written["proxy_token"], output)

    def test_existing_service_is_kept_unless_rotated(self) -> None:
        instance = {"type": "user-provided", "tags": [PROXY_NAME]}
        code, calls, _, _ = self.run_command(instance)
        self.assertEqual((code, calls), (0, []))
        code, calls, written, output = self.run_command(instance, rotate=True)
        self.assertEqual(calls[0][0], "update-user-provided-service")
        self.assertIn("cf restage ecn-impact-analysis-dashboard-api-new", output)
        self.assertNotIn(written["proxy_token"], output)

    def test_conflicting_service_aborts(self) -> None:
        for instance in ({"type": "managed", "tags": [PROXY_NAME]}, {"type": "user-provided", "tags": ["other"]}):
            with self.assertRaises(setup_local_bindings.SetupError):
                self.run_command(instance)

    def test_proxy_credential_is_never_written_to_vcap_local(self) -> None:
        with self.assertRaisesRegex(setup_local_bindings.SetupError, re.escape("public-proxy")):
            setup_local_bindings.command_local(["public-proxy"])


class HanaUpsCommandTests(unittest.TestCase):
    """hana-ups copies HANA_SCHEMA only when explicitly asked to."""

    def run_command(self, with_schema: bool) -> dict:
        """Run command_hana_ups against a temporary env file and fake cf calls.

        Args:
            with_schema: Pass --with-schema.

        Returns:
            The credentials written to the temporary file passed to cf.
        """
        import tempfile

        written: dict = {}

        def fake_run_cf(*args: str) -> str:
            if "-p" in args:
                written.update(json.loads(Path(args[args.index("-p") + 1]).read_text()))
            return ""

        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "HANA_ADDRESS=h.example.com\nHANA_PORT=443\nHANA_USER=LOGIN_USER\n"
                "HANA_PASSWORD=not-a-real-password\nHANA_SCHEMA=OTHER_SCHEMA\n",
                encoding="utf-8",
            )
            with (
                patch.object(setup_local_bindings, "run_cf", fake_run_cf),
                patch.object(setup_local_bindings, "current_space_guid", lambda config: "space-guid"),
                patch.object(setup_local_bindings, "service_instance", lambda name, guid: {}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(setup_local_bindings.command_hana_ups(env_file, with_schema), 0)
        return written

    def test_schema_is_left_out_by_default(self) -> None:
        written = self.run_command(with_schema=False)
        self.assertNotIn("schema", written)
        self.assertEqual(written["user"], "LOGIN_USER")
        self.assertIs(written["encrypt"], True)
        self.assertIs(written["sslValidateCertificate"], True)

    def test_schema_is_copied_with_the_flag(self) -> None:
        self.assertEqual(self.run_command(with_schema=True)["schema"], "OTHER_SCHEMA")


if __name__ == "__main__":
    unittest.main()
