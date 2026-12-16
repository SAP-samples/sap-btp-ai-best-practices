"""Parity tests: ``api/`` must prepare the same SAP-RPT-1 requests as the research code.

They are slow (the invoice cache has 2 million rows) and need the research cache, so they are not
part of ``tests/unit``. Run them from the repository root with:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/parity -q
"""

import socket

import pytest

from tests.parity import research_cache


def pytest_collection_modifyitems(config, items):
    """Mark every test of this folder and skip it when the research cache is not on the machine."""
    skip = pytest.mark.skip(reason="research cache not on this machine")
    for item in items:
        if "tests/parity" in str(item.fspath):
            item.add_marker(pytest.mark.parity)
            if not research_cache.available():
                item.add_marker(skip)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Block every network connection, so neither AI Core nor HANA can be reached."""

    def _refuse(*_args, **_kwargs):
        raise AssertionError("parity tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
