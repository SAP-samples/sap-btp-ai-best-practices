"""Source-data settings: generic defaults and the optional JSON override file.

Checks, without HANA or source files:

* Without a settings file the generic defaults apply (they match the
  anonymized demo data, e.g. the awareness company "Sample Retailer").
* A settings file named by SOURCE_SETTINGS_FILE overrides single keys and
  keeps the defaults for the others; ``_comment`` keys are allowed.
* The budget DMA lookup in io_utils uses the configured special cases.
* setup_local_bindings.py takes the AI Core instance name from
  AICORE_SERVICE_NAME and refuses a remaining placeholder.

Run:
    cd api && ../.venv/bin/python -m pytest tests/test_source_settings.py -v
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import source_settings
from app.regressor import io_utils

APP_ROOT = Path(__file__).resolve().parents[2]


def load_setup_module():
    """Import scripts/setup_local_bindings.py as a module (it is not a package)."""
    spec = importlib.util.spec_from_file_location("setup_local_bindings", APP_ROOT / "scripts" / "setup_local_bindings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SourceSettingsTests(unittest.TestCase):
    """Defaults and overrides of app.source_settings."""

    def setUp(self) -> None:
        source_settings.get_source_settings.cache_clear()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        source_settings.get_source_settings.cache_clear()
        self.tmp.cleanup()

    def with_file(self, content: dict) -> mock._patch:
        """Point SOURCE_SETTINGS_FILE at a temporary JSON file with ``content``."""
        path = Path(self.tmp.name) / "settings.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        return mock.patch.dict(os.environ, {"SOURCE_SETTINGS_FILE": str(path)})

    def test_defaults_without_a_settings_file(self) -> None:
        missing = Path(self.tmp.name) / "missing.json"
        with mock.patch.dict(os.environ, {"SOURCE_SETTINGS_FILE": str(missing)}):
            settings = source_settings.get_source_settings()
        self.assertEqual(settings.master_tables_file, "master_tables.xlsx")
        self.assertEqual(settings.awareness_company, "Sample Retailer")
        self.assertEqual(settings.budget_market_aliases, {})
        self.assertEqual(settings.budget_dma_market_city, {})

    def test_file_overrides_single_keys(self) -> None:
        with self.with_file({"_comment": "x", "master_tables_file": "tables.xlsx"}):
            settings = source_settings.get_source_settings()
        self.assertEqual(settings.master_tables_file, "tables.xlsx")
        self.assertEqual(settings.awareness_company, "Sample Retailer")

    def test_budget_dma_lookup_uses_configured_special_cases(self) -> None:
        content = {"budget_dma_market_city": {"Muenchen-Sued, BY": "Muenchen Sued", "National": None}}
        with self.with_file(content):
            self.assertEqual(io_utils._extract_market_city("Muenchen-Sued, BY"), "Muenchen Sued")
            self.assertIsNone(io_utils._extract_market_city("National"))
            # Not listed: default rule, text before the comma and the hyphen.
            self.assertEqual(io_utils._extract_market_city("Essen-Nord, NW"), "Essen")

    def test_example_file_is_valid(self) -> None:
        example = APP_ROOT / "api" / "app" / "config" / "source_settings.example.json"
        with mock.patch.dict(os.environ, {"SOURCE_SETTINGS_FILE": str(example)}):
            settings = source_settings.get_source_settings()
        self.assertEqual(settings.awareness_company, "Sample Retailer")


class ServiceNameOverrideTests(unittest.TestCase):
    """AICORE_SERVICE_NAME replaces the services.json placeholder."""

    def setUp(self) -> None:
        self.setup = load_setup_module()
        self.tmp = tempfile.TemporaryDirectory()
        # An api/.env that does not exist, so only the shell value counts.
        self.setup.API_ENV_FILE = Path(self.tmp.name) / ".env"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_override_replaces_the_placeholder(self) -> None:
        services = {"aicore": {"name": "__AICORE_INSTANCE__"}, "hana": {"name": "db"}}
        with mock.patch.dict(os.environ, {"AICORE_SERVICE_NAME": "my-aicore"}):
            self.setup.apply_service_name_overrides(services)
        self.assertEqual(services["aicore"]["name"], "my-aicore")
        self.assertEqual(services["hana"]["name"], "db")

    def test_remaining_placeholder_is_refused_only_when_used(self) -> None:
        services = {"aicore": {"name": "__AICORE_INSTANCE__"}, "hana": {"name": "db"}}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AICORE_SERVICE_NAME", None)
            # Loading the config never fails: hana-ups does not need AI Core.
            self.setup.apply_service_name_overrides(services)
        self.assertEqual(self.setup.require_instance_name("hana", services["hana"]), "db")
        with self.assertRaises(self.setup.SetupError) as raised:
            self.setup.require_instance_name("aicore", services["aicore"])
        self.assertIn("AICORE_SERVICE_NAME", str(raised.exception))

    def test_env_file_value_is_used(self) -> None:
        self.setup.API_ENV_FILE.write_text("AICORE_SERVICE_NAME=from-env-file\nHANA_PASSWORD=x\n", encoding="utf-8")
        services = {"aicore": {"name": "__AICORE_INSTANCE__"}}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AICORE_SERVICE_NAME", None)
            self.setup.apply_service_name_overrides(services)
        self.assertEqual(services["aicore"]["name"], "from-env-file")


if __name__ == "__main__":
    unittest.main()
