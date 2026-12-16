"""User authentication and 3-role RBAC contract (api/app/security.py).

Signs real RS256 JWTs with an ephemeral RSA keypair and binds a fake XSUAA
service through ``VCAP_SERVICES`` carrying the matching ``verificationkey``.
Tokens are therefore validated end to end by SAP's real ``sap-xssec`` library
with no validator mocking.
"""

import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.routers.user_session import router as user_session_router
from app.security import (
    AppRole,
    AuthenticatedUser,
    load_xsuaa_credentials,
    require_roles,
)

CLIENT_ID = "sb-ar-cash-forecast-test!t1"
XSAPPNAME = "ar-cash-forecast-test!t1"


def make_key():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_pem = private_key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()
    return private_key, public_pem


SIGNING_KEY, PUBLIC_PEM = make_key()
OTHER_KEY, _ = make_key()


# Business Partner tokens carry the CompanyCode attribute (xs-security.json).
DEFAULT_ATTRIBUTES = {"CompanyCode": ["DEMO"]}


def make_token(
    scopes=(f"{XSAPPNAME}.User", f"{XSAPPNAME}.BusinessPartner"),
    key=SIGNING_KEY,
    expires_in=600,
    attributes=DEFAULT_ATTRIBUTES,
):
    """Sign a fake XSUAA user token; ``attributes`` becomes ``xs.user.attributes``."""
    now = int(time.time())
    claims = {
        "cid": CLIENT_ID,
        "zid": "zone-1",
        "aud": [CLIENT_ID],
        "scope": list(scopes),
        "grant_type": "authorization_code",
        "user_name": "jane.doe@example.com",
        "email": "jane.doe@example.com",
        "given_name": "Jane",
        "family_name": "Doe",
        "iat": now,
        "exp": now + expires_in,
    }
    if attributes is not None:
        claims["xs.user.attributes"] = attributes
    return jwt.encode(claims, key, algorithm="RS256")


@pytest.fixture
def client(monkeypatch):
    vcap = {
        "xsuaa": [
            {
                "credentials": {
                    "clientid": CLIENT_ID,
                    "clientsecret": "not-used-by-offline-validation",
                    "xsappname": XSAPPNAME,
                    "url": "https://test.authentication.example.com",
                    "uaadomain": "authentication.example.com",
                    "verificationkey": PUBLIC_PEM,
                }
            }
        ]
    }
    monkeypatch.setenv("VCAP_SERVICES", json.dumps(vcap))
    monkeypatch.delenv("AUTH_MODE", raising=False)
    monkeypatch.delenv("XSAPPNAME", raising=False)
    monkeypatch.setenv("APP_ENV", "production")

    app = FastAPI()
    app.include_router(user_session_router)

    @app.post("/api/hm-approve")
    def hm_approve(
        user: AuthenticatedUser = Depends(require_roles(AppRole.HEDGE_MANAGER)),
    ):
        return {"user_id": user.user_id, "role": user.active_role.value}

    @app.post("/api/bp-edit")
    def bp_edit(
        user: AuthenticatedUser = Depends(require_roles(AppRole.BUSINESS_PARTNER)),
    ):
        return {"user_id": user.user_id, "role": user.active_role.value}

    return TestClient(app)


def test_valid_bp_token_returns_single_role(client):
    response = client.get("/api/me", headers={"Authorization": f"Bearer {make_token()}"})
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == "jane.doe@example.com"
    assert body["display_name"] == "Jane Doe"
    assert body["roles"] == ["business_partner"]
    assert body["active_role"] == "business_partner"
    assert body["sign_in_required"] is True
    assert body["can_switch_role"] is False
    assert body["company_codes"] == ["DEMO"]


def test_bp_token_without_company_code_is_forbidden(client):
    """Fail closed: a BP role without CompanyCode values gives no access."""
    for attributes in (None, {}, {"CompanyCode": []}, {"CompanyCode": ["*"]}):
        token = make_token(attributes=attributes)
        response = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 403
        assert "No company code" in response.json()["detail"]


def test_bp_company_codes_are_normalized_and_merged(client):
    token = make_token(attributes={"CompanyCode": [" demo", "OTHR", "DEMO", "*"]})
    response = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["company_codes"] == ["DEMO", "OTHR"]


def test_hm_keeps_global_view_without_attribute(client):
    token = make_token(
        scopes=(f"{XSAPPNAME}.User", f"{XSAPPNAME}.HedgeManager"), attributes=None
    )
    response = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["company_codes"] == ["*"]


def test_multi_role_xsuaa_user_can_switch_within_granted_roles(client):
    token = make_token(
        scopes=(
            f"{XSAPPNAME}.User",
            f"{XSAPPNAME}.HedgeManager",
            f"{XSAPPNAME}.Auditor",
        )
    )
    res_default = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert res_default.status_code == 200
    assert res_default.json()["roles"] == ["hedge_manager", "auditor"]
    assert res_default.json()["active_role"] == "hedge_manager"
    assert res_default.json()["can_switch_role"] is True

    res_auditor = client.get(
        "/api/me",
        headers={
            "Authorization": f"Bearer {token}",
            "X-Active-Role": "auditor",
        },
    )
    assert res_auditor.status_code == 200
    assert res_auditor.json()["active_role"] == "auditor"

    # Attempting to escalate to ungranted BusinessPartner role is forbidden
    res_escalate = client.get(
        "/api/me",
        headers={
            "Authorization": f"Bearer {token}",
            "X-Active-Role": "business_partner",
        },
    )
    assert res_escalate.status_code == 403


def test_role_guard_blocks_wrong_role(client):
    bp_token = make_token(scopes=(f"{XSAPPNAME}.User", f"{XSAPPNAME}.BusinessPartner"))
    hm_token = make_token(scopes=(f"{XSAPPNAME}.User", f"{XSAPPNAME}.HedgeManager"))
    aud_token = make_token(scopes=(f"{XSAPPNAME}.User", f"{XSAPPNAME}.Auditor"))

    assert client.post("/api/hm-approve", headers={"Authorization": f"Bearer {bp_token}"}).status_code == 403
    assert client.post("/api/hm-approve", headers={"Authorization": f"Bearer {aud_token}"}).status_code == 403
    assert client.post("/api/hm-approve", headers={"Authorization": f"Bearer {hm_token}"}).status_code == 200
    assert client.post("/api/bp-edit", headers={"Authorization": f"Bearer {hm_token}"}).status_code == 403
    assert client.post("/api/bp-edit", headers={"Authorization": f"Bearer {bp_token}"}).status_code == 200


def test_user_scope_without_business_role_is_forbidden(client):
    token = make_token(scopes=(f"{XSAPPNAME}.User",))
    response = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 403


def test_missing_token_requires_sign_in(client):
    response = client.get("/api/me")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_token_signed_by_another_key_is_rejected(client):
    response = client.get(
        "/api/me", headers={"Authorization": f"Bearer {make_token(key=OTHER_KEY)}"}
    )
    assert response.status_code == 401


def test_expired_token_is_rejected(client):
    response = client.get(
        "/api/me", headers={"Authorization": f"Bearer {make_token(expires_in=-60)}"}
    )
    assert response.status_code == 401


def test_missing_binding_fails_closed(client, monkeypatch):
    monkeypatch.delenv("VCAP_SERVICES")
    response = client.get("/api/me", headers={"Authorization": f"Bearer {make_token()}"})
    assert response.status_code == 500


def test_local_mode_allows_role_switching(client, monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "local")
    monkeypatch.setenv("APP_ENV", "development")
    res = client.get("/api/me", headers={"X-Demo-Role": "auditor"})
    assert res.status_code == 200
    body = res.json()
    assert body["active_role"] == "auditor"
    assert body["can_switch_role"] is True
    assert body["sign_in_required"] is False
    assert set(body["roles"]) == {"business_partner", "hedge_manager", "auditor"}
    assert client.post("/api/bp-edit", headers={"X-Demo-Role": "auditor"}).status_code == 403


def test_local_mode_is_refused_in_production(client, monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "local")
    response = client.get("/api/me")
    assert response.status_code == 500


def test_public_mode_supports_demo_role_switcher(client, monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "public")
    monkeypatch.delenv("VCAP_SERVICES")
    res = client.get("/api/me", headers={"X-Demo-Role": "hedge_manager"})
    assert res.status_code == 200
    body = res.json()
    assert body["active_role"] == "hedge_manager"
    assert body["can_switch_role"] is True
    assert body["sign_in_required"] is False
    assert client.post("/api/hm-approve", headers={"X-Demo-Role": "hedge_manager"}).status_code == 200
    assert client.post("/api/hm-approve", headers={"X-Demo-Role": "business_partner"}).status_code == 403


def test_unknown_mode_is_refused(client, monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "none")
    response = client.get("/api/me", headers={"Authorization": f"Bearer {make_token()}"})
    assert response.status_code == 500


def test_credentials_found_by_tag(monkeypatch):
    vcap = {"user-provided": [{"tags": ["xsuaa"], "credentials": {"clientid": "x"}}]}
    monkeypatch.setenv("VCAP_SERVICES", json.dumps(vcap))
    assert load_xsuaa_credentials() == {"clientid": "x"}
