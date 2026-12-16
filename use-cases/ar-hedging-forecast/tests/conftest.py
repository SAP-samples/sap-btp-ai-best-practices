"""Shared pytest setup: keep tests isolated from SAP HANA and from the developer's AI Core binding.

AI Core: ``app.main`` calls ``load_local_bindings()``, which copies the
developer's ``vcap-local.json`` into ``VCAP_SERVICES``. In tests that would make
the API see a real AI Core binding and start real (slow, billed) LLM calls, e.g.
through event-driven AI guidance precomputation. Setting ``VCAP_SERVICES`` to an
empty object before any app module is imported makes ``load_local_bindings()`` a
no-op (an existing value always wins) and makes ``is_aicore_bound()`` return
False. Tests that need a binding install a fake one with
``monkeypatch.setenv("VCAP_SERVICES", ...)``.

SAP HANA: three independent barriers, because tests delete and rewrite tables.
1. The ``HANA_*`` credentials are blanked before any app module is imported.
   ``load_dotenv()`` never overrides an existing variable, so ``api/.env`` cannot
   bring them back.
2. Every test gets its own temporary SQLite file through ``TEST_DATABASE_URL``.
   A test that forgets to set the variable therefore still runs on SQLite.
3. ``app.db.connection.refuse_hana_inside_pytest`` stops the connection itself.

Run the suite with:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit -q
"""

import os

import pytest

os.environ["VCAP_SERVICES"] = "{}"
for _name in ("HANA_ADDRESS", "HANA_PORT", "HANA_USER", "HANA_PASSWORD", "HANA_SCHEMA"):
    os.environ[_name] = ""


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    """Point every test at its own empty SQLite file and forget any cached engine.

    Args:
        tmp_path: pytest temporary folder of the test.
        monkeypatch: pytest helper that restores the environment afterwards.

    Yields:
        None. Tests that need their own database may set TEST_DATABASE_URL again.
    """
    from app.db.connection import reset_engine
    from app.db.schema import reset_schema_ready

    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{tmp_path / 'autouse_isolated.db'}")
    reset_engine()
    reset_schema_ready()
    yield
    reset_engine()
    reset_schema_ready()


def pytest_configure(config):
    """Register the marker of the tests that compare ``api/`` with the research code."""
    config.addinivalue_line("markers", "parity: compares api/ with the research cache (needs local customer data)")
