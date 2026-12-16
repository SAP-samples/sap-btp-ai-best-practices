"""The forecast only uses the deployment of the validated model name and version.

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_rpt_deployment.py -q
"""

from __future__ import annotations

import pytest

from app.forecasting import rpt_client
from app.forecasting.rpt_client import RPTClientError, SAPRPTClient


def _configuration(ident: str, name: str, version: str = "1") -> dict:
    """AI Core configuration of a model."""
    return {"id": ident, "parameterBindings": [{"key": "modelName", "value": name}, {"key": "modelVersion", "value": version}]}


CONFIGURATIONS = [
    _configuration("c-ok", "sap-rpt-1.6"),
    _configuration("c-large", "sap-rpt-1.6-large"),
    _configuration("c-old", "sap-rpt-1.5"),
    _configuration("c-v2", "sap-rpt-1.6", "2"),
]


@pytest.fixture()
def client(monkeypatch):
    """Client whose management calls answer from a list of (configuration id, deployment id)."""

    def build(*deployments):
        class Response:
            status_code = 200

            def __init__(self, resources):
                self._resources = resources

            def json(self):
                return {"resources": self._resources}

        def get(url, **_):
            if url.endswith("/lm/configurations"):
                return Response(CONFIGURATIONS)
            return Response([{"id": d, "configurationId": c, "deploymentUrl": f"https://example/{d}/"} for c, d in deployments])

        monkeypatch.setattr(rpt_client.requests, "get", get)
        c = SAPRPTClient(model_name="sap-rpt-1.6", model_version="1", use_cache=False)
        monkeypatch.setattr(c, "_headers", lambda **_: {})
        monkeypatch.setattr(c, "_base_v2_url", lambda: "https://example/v2")
        return c

    return build


def test_the_exact_model_and_version_is_chosen(client):
    """Other models and versions are ignored."""
    assert client(("c-large", "d1"), ("c-v2", "d2"), ("c-ok", "d3")).discover_deployment_url() == "https://example/d3"


@pytest.mark.parametrize("other", ["c-large", "c-old", "c-v2"])
def test_another_model_is_never_used_instead(client, other):
    """Without the exact model the forecast stops."""
    with pytest.raises(RPTClientError, match="No RUNNING AI Core deployment of 'sap-rpt-1.6' version '1'"):
        client((other, "d1")).discover_deployment_url()


def test_two_deployments_of_the_model_are_an_error(client):
    """The choice would be arbitrary."""
    with pytest.raises(RPTClientError, match="More than one RUNNING .*d1, d2"):
        client(("c-ok", "d1"), ("c-ok", "d2")).discover_deployment_url()
