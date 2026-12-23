"""Pytest session bootstrap for local, non-secret settings.

Loads gitignored ``api/.env`` at collection time so tests see the same
non-secret runtime settings (model name, limits) as a local API process.

Credentials are not read from ``api/.env``: opt-in live tests (HANA round
trips, SAP Generative AI Hub smoke tests) use the service bindings in the
gitignored ``vcap-local.json`` written by ``scripts/setup_local_bindings.py``.
Unit tests never see those bindings (``tests/unit/conftest.py`` sets an empty
``VCAP_SERVICES``).

Existing process environment variables win (``override=False``) so Cloud
Foundry / CI environments keep precedence over the local file.
"""

from pathlib import Path

from dotenv import load_dotenv

# Load once at import; the repository root is this file's directory.
load_dotenv(Path(__file__).parent / "api" / ".env", override=False)
