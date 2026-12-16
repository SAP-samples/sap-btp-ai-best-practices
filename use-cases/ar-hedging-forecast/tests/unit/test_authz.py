"""Company-code authorization rules (api/app/authz.py).

Pure unit tests: no database and no HTTP client. They pin the rules every
router and agent tool relies on.

Run with:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_authz.py -q
"""

import pytest
from fastapi import HTTPException

from app.authz import (
    CompanyAccessError,
    agent_company_scope,
    allowed_company_codes,
    assert_company_access,
    can_access_company,
    resolve_company_code,
    scoped_tool_company_code,
)
from app.security import AppRole, AuthenticatedUser


def _user(role: AppRole, codes=("*",)) -> AuthenticatedUser:
    return AuthenticatedUser(user_id=f"u-{role.value}", roles=(role,), active_role=role, company_codes=codes)


BP_DEMO = _user(AppRole.BUSINESS_PARTNER, ("DEMO",))
BP_MULTI = _user(AppRole.BUSINESS_PARTNER, ("OTHR", "DEMO"))
BP_DEMO_ALL = _user(AppRole.BUSINESS_PARTNER, ("*",))
HM = _user(AppRole.HEDGE_MANAGER)
AUDITOR = _user(AppRole.AUDITOR)


def test_allowed_codes_only_restrict_business_partners():
    assert allowed_company_codes(BP_DEMO) == ("DEMO",)
    assert allowed_company_codes(BP_MULTI) == ("OTHR", "DEMO")
    assert allowed_company_codes(BP_DEMO_ALL) is None
    assert allowed_company_codes(HM) is None
    assert allowed_company_codes(AUDITOR) is None


def test_can_access_company():
    assert can_access_company(BP_DEMO, "demo")
    assert not can_access_company(BP_DEMO, "OTHR")
    assert not can_access_company(BP_DEMO, None)
    assert can_access_company(HM, "OTHR")


def test_assert_company_access_raises_403():
    assert_company_access(BP_MULTI, "OTHR")
    with pytest.raises(HTTPException) as exc:
        assert_company_access(BP_DEMO, "OTHR")
    assert exc.value.status_code == 403


def test_resolve_company_code():
    assert resolve_company_code(BP_DEMO, None) == "DEMO"
    assert resolve_company_code(BP_MULTI, None) == "OTHR"
    assert resolve_company_code(BP_MULTI, " demo ") == "DEMO"
    with pytest.raises(HTTPException):
        resolve_company_code(BP_DEMO, "OTHR")
    assert resolve_company_code(HM, None) is None
    assert resolve_company_code(HM, "othr") == "OTHR"


def test_agent_tool_scope_follows_the_caller():
    # Outside any request the tools are unrestricted (background jobs).
    assert scoped_tool_company_code(None) is None
    assert scoped_tool_company_code("OTHR") == "OTHR"

    with agent_company_scope(BP_DEMO):
        assert scoped_tool_company_code(None) == "DEMO"
        assert scoped_tool_company_code("demo") == "DEMO"
        with pytest.raises(CompanyAccessError):
            scoped_tool_company_code("OTHR")

    with agent_company_scope(HM):
        assert scoped_tool_company_code("OTHR") == "OTHR"

    # The scope is reset after the block.
    assert scoped_tool_company_code("OTHR") == "OTHR"
