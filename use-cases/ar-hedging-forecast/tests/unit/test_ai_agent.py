"""Unit tests for the embedded LangGraph ReAct agent, HANA tools, persistence, and token logging."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.config import load_config
from app.agent.models import AgentResult, DrilldownAiGuidance, RecommendedAction
from app.agent.providers import ResponsesCompatibleChatOpenAI
from app.agent.skills import SkillLoader
from app.agent.tools import (
    analyze_currency_accuracy_history,
    analyze_payer_concentration,
    get_active_risk_alerts,
    get_currency_forecast_snapshot,
    inspect_bp_submission_and_overrides,
    inspect_sales_plan_and_bank_evidence,
)
from app.db.connection import reset_engine
from app.db.schema import reset_schema_ready
from app.main import app
from app.observability.llm_usage_logging import extract_token_usage
from app.services.ai_guidance_service import (
    AGENT_CONFIG_PATH,
    set_agent_runtime_for_testing,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = REPO_ROOT / "api" / "sample_data"
HM_HEADERS = {"X-Demo-Role": "hedge_manager"}
BP_HEADERS = {"X-Demo-Role": "business_partner"}


class FakeAgentRuntime:
    """Deterministic async stand-in for AgentRuntime used in unit tests."""

    def __init__(self, *, should_fail: bool = False, model_name: str = "gpt-6-luna") -> None:
        self.should_fail = should_fail
        self.calls: List[dict[str, Any]] = []
        self.config = SimpleNamespace(model=SimpleNamespace(name=model_name))

    async def ainvoke(self, text: str, context_id: str, attachments=(), response_model=None) -> AgentResult:
        self.calls.append({"text": text, "context_id": context_id, "response_model": response_model})
        if self.should_fail:
            raise RuntimeError("Simulated AI Core timeout")

        guidance = DrilldownAiGuidance(
            posture="CAUTION",
            headline="CHF shows mild historical upward bias (+6.0%) but stabilized in recent months.",
            trigger_explanation="Triggered by Historical AI accuracy drift in CHF (WAPE 15.9%).",
            whats_healthy=[
                "P10–P90 band captured 8 of 10 closed months (80% coverage).",
                "Committed Open Invoices and Open Sales Orders account for 85.0% of the forecast.",
            ],
            whats_at_risk=[
                "Historical bias of +6.0% with 5/10 months over +10% creates over-hedging exposure.",
            ],
            root_cause_diagnosis=[
                "83.2% of forecast variance stems from payment timing rather than sales-plan volume.",
            ],
            recommended_actions=[
                RecommendedAction(
                    action="Confirm September payment dates with the Business Partner for top CHF accounts.",
                    target_tab="top_accounts",
                    priority="high",
                ),
                RecommendedAction(
                    action="Consider hedging closer to Prudent P33 to offset the historical +6.0% bias.",
                    target_tab="horizons",
                    priority="medium",
                ),
            ],
            role_recommendation="Monitor top CHF accounts and evaluate Prudent P33 before approving the hedge.",
        )

        tool_call_msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_skill_1",
                    "name": "load_skill",
                    "args": {"skill_names": ["treasury-risk-diagnosis", "ar-forecast-language-guardrails"]},
                },
                {
                    "id": "call_snap_1",
                    "name": "get_currency_forecast_snapshot",
                    "args": {"cycle": "2026-08", "currency": "CHF"},
                },
                {
                    "id": "call_hist_1",
                    "name": "analyze_currency_accuracy_history",
                    "args": {"cycle": "2026-08", "currency": "CHF"},
                },
            ],
            usage_metadata={
                "input_tokens": 1200,
                "output_tokens": 180,
                "total_tokens": 1380,
                "input_token_details": {"cache_read": 400, "cache_creation": 50},
            },
        )
        final_msg = AIMessage(
            content="Investigation complete.",
            usage_metadata={
                "input_tokens": 1800,
                "output_tokens": 220,
                "total_tokens": 2020,
                "input_token_details": {"cache_read": 600},
            },
        )
        formatter_msg = AIMessage(
            content="{}",
            usage_metadata={
                "input_tokens": 500,
                "output_tokens": 190,
                "total_tokens": 690,
                "input_token_details": {"cache_read": 100},
            },
        )
        return AgentResult(
            output_text="Investigation complete.",
            output_parsed=guidance,
            messages=[HumanMessage(content=text), tool_call_msg, final_msg],
            formatter_message=formatter_msg,
        )

    async def aclose(self) -> None:
        return None


@pytest.fixture
def seeded_client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_ai_agent.db"
    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("AUTH_MODE", "public")
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("AI_GUIDANCE_EVENT_PRECOMPUTE", "false")
    monkeypatch.setenv(
        "VCAP_APPLICATION",
        json.dumps(
            {
                "application_name": "ar-cash-forecast-api",
                "space_name": "dev",
                "organization_name": "ai-org",
            }
        ),
    )
    reset_engine()
    reset_schema_ready()

    scripts_dir = str(REPO_ROOT / "api" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from seed_hana import seed_from_bundle

    seed_from_bundle(SAMPLE_DATA_DIR, replace=True)
    with TestClient(app) as client:
        yield client

    set_agent_runtime_for_testing(None)
    reset_engine()
    reset_schema_ready()


def test_agent_config_and_domain_skills_load_cleanly():
    cfg = load_config(AGENT_CONFIG_PATH)
    assert cfg.model.provider == "openai"
    assert cfg.model.use_responses_api is True
    assert cfg.a2a.enabled is False
    assert cfg.memory.table_name == "ARCF_AGENT_MEMORY"

    loader = SkillLoader(cfg.skills.directory, cfg.skills.max_loaded_characters, cfg.skills.allowed)
    summaries = loader.scan()
    names = [s.name for s in summaries]
    assert names == [
        "ar-forecast-language-guardrails",
        "bp-override-review",
        "treasury-risk-diagnosis",
    ]
    loaded = loader.load(["treasury-risk-diagnosis", "bp-override-review"])
    assert "===== SKILL: treasury-risk-diagnosis =====" in loaded
    assert "===== SKILL: bp-override-review =====" in loaded


def test_responses_payload_strips_n_and_provider_item_ids(monkeypatch):
    instance = object.__new__(ResponsesCompatibleChatOpenAI)

    def fake_super(self, input_, *, stop=None, **kwargs):
        return {
            "model": "gpt-6-luna",
            "n": 1,
            "input": [
                {"id": "msg_123", "type": "message", "role": "assistant", "content": "hi"},
                {"id": "rs_456", "type": "reasoning", "encrypted_content": "opaque_blob"},
                {
                    "id": "fc_789",
                    "type": "function_call",
                    "call_id": "call_keep_me",
                    "name": "get_currency_forecast_snapshot",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_keep_me", "output": "{}"},
            ],
        }

    monkeypatch.setattr(
        ResponsesCompatibleChatOpenAI.__bases__[0],
        "_get_request_payload",
        fake_super,
    )
    monkeypatch.setattr(
        ResponsesCompatibleChatOpenAI,
        "_use_responses_api",
        lambda self, payload: True,
    )
    cleaned = instance._get_request_payload([])

    assert "n" not in cleaned
    assert all("id" not in item for item in cleaned["input"])
    assert cleaned["input"][1]["encrypted_content"] == "opaque_blob"
    assert cleaned["input"][2]["call_id"] == "call_keep_me"


def test_six_hana_investigation_tools(seeded_client: TestClient):
    snap = json.loads(get_currency_forecast_snapshot.invoke({"cycle": "2026-08", "currency": "CHF"}))
    assert snap["currency"] == "CHF"
    assert snap["is_hedged_fx"] is True
    assert snap["ai_total_dc"] > 0
    assert len(snap["components"]) == 4
    assert len(snap["variance_drivers"]) == 5

    hist = json.loads(analyze_currency_accuracy_history.invoke({"cycle": "2026-08", "currency": "CHF"}))
    # 7 closed 2026 sales-plan / month-end forecast months (target months 2026-02..2026-08)
    assert hist["closed_months"] >= 6  # August is still open at the cut-off
    assert hist["bias_direction"] in ("OVER_FORECAST_BIAS", "UNDER_FORECAST_BIAS", "NEUTRAL_BIAS")
    # Future Sep 2026 actuals must not appear in closed history while 2026-08 is open
    assert all(m["target_month"] != "2026-09" for m in hist["monthly_history"])

    conc = json.loads(analyze_payer_concentration.invoke({"cycle": "2026-08", "currency": "CHF"}))
    assert conc["currency"] == "CHF"

    bp = json.loads(inspect_bp_submission_and_overrides.invoke({"cycle": "2026-08", "currency": "CHF"}))
    assert bp["submission_status"] == "DRAFT"
    assert bp["is_edited"] is False

    alerts = json.loads(get_active_risk_alerts.invoke({"cycle": "2026-08", "currency": "CHF"}))
    assert alerts["alerts_count"] >= 1

    plan_ev = json.loads(inspect_sales_plan_and_bank_evidence.invoke({"cycle": "2026-08", "currency": "EUR"}))
    assert plan_ev["sales_plan_context"]["sales_org_rows"] > 0
    assert plan_ev["bank_evidence_for_currency"]["records_count"] > 0


def test_ai_guidance_hana_persistence_invalidation_and_token_logging(
    seeded_client: TestClient, capsys
):
    fake_rt = FakeAgentRuntime()
    set_agent_runtime_for_testing(fake_rt)  # type: ignore[arg-type]

    # 1. First request executes agent, persists in ARCF_AI_GUIDANCE, and logs token usage
    req_body = {
        "entry_source": "hm_alert_card",
        "focus_alert_id": "drift-2026-08-CHF",
        "focus_alert_category": "OVERHEDGING_DRIFT",
        "focus_alert_title": "Historical AI accuracy drift in CHF (WAPE 15.9%)",
        "force_refresh": False,
    }
    res1 = seeded_client.post(
        "/api/cycles/2026-08/lines/CHF/ai-guidance",
        json=req_body,
        headers={**HM_HEADERS, "x-user-id": "hedge.manager@example.com"},
    )
    assert res1.status_code == 200
    body1 = res1.json()
    assert body1["from_store"] is False
    assert body1["model"] == "gpt-6-luna"
    assert body1["guidance"]["posture"] == "CAUTION"
    assert "get_currency_forecast_snapshot" in body1["tools_used"]
    assert "treasury-risk-diagnosis" in body1["skills_used"]
    assert len(fake_rt.calls) == 1

    # Verify btp.llm_usage.v1 stdout events
    captured = capsys.readouterr().out.strip().splitlines()
    events = [json.loads(line) for line in captured if "btp.llm_usage.v1" in line]
    assert len(events) == 3  # 2 agent AIMessages + 1 structured formatter AIMessage
    for ev in events:
        assert ev["schema_version"] == "btp.llm_usage.v1"
        assert ev["event_type"] == "llm_usage"
        assert ev["llm_endpoint"] == "responses"
        assert ev["app_name"] == "ar-cash-forecast-api"
        assert ev["space_name"] == "dev"
        assert ev["org_name"] == "ai-org"
        assert ev["outcome"] == "success"
        assert ev["user_hash"] is not None
        assert "hedge.manager@example.com" not in json.dumps(ev)
        assert "cache_read_input_tokens" in ev
        assert "cache_write_input_tokens" in ev
        assert "input_total_tokens" in ev

    # Verify Monitoring alerts flag has_ai_guidance=True for persisted CHF drift alert
    mon = seeded_client.get("/api/cycles/2026-08/monitoring", headers=HM_HEADERS).json()
    chf_alert = next(a for a in mon["alerts"] if a["id"] == "drift-2026-08-CHF")
    assert chf_alert["has_ai_guidance"] is True

    # 2. Second request serves immediately from HANA (0 new LLM calls)
    res2 = seeded_client.post(
        "/api/cycles/2026-08/lines/CHF/ai-guidance",
        json=req_body,
        headers=HM_HEADERS,
    )
    assert res2.status_code == 200
    assert res2.json()["from_store"] is True
    assert len(fake_rt.calls) == 1

    # 3. Manual Regenerate runs agent again and supersedes previous row
    res3 = seeded_client.post(
        "/api/cycles/2026-08/lines/CHF/ai-guidance",
        json={**req_body, "force_refresh": True},
        headers=HM_HEADERS,
    )
    assert res3.status_code == 200
    assert res3.json()["from_store"] is False
    assert res3.json()["trigger_source"] == "MANUAL_REGENERATE"
    assert len(fake_rt.calls) == 2

    # 4. BP editing CHF changes STATE_FINGERPRINT -> automatic invalidation on next request
    sub = seeded_client.get("/api/cycles/2026-08/submission", headers=BP_HEADERS).json()
    chf_line = next(ln for ln in sub["lines"] if ln["currency"] == "CHF")
    patch_res = seeded_client.patch(
        f"/api/submissions/{sub['submission_id']}/lines/CHF",
        json={
            "bp_value_dc": round(chf_line["ai_baseline_dc"] * 0.90, 2),
            "reason": "Key Swiss distributor confirmed payment moving to early October.",
        },
        headers=BP_HEADERS,
    )
    assert patch_res.status_code == 200

    res4 = seeded_client.post(
        "/api/cycles/2026-08/lines/CHF/ai-guidance",
        json=req_body,
        headers=HM_HEADERS,
    )
    assert res4.status_code == 200
    assert res4.json()["from_store"] is False
    assert len(fake_rt.calls) == 3


def test_ai_guidance_error_path_emits_error_usage_event(
    seeded_client: TestClient, capsys
):
    failing_rt = FakeAgentRuntime(should_fail=True)
    set_agent_runtime_for_testing(failing_rt)  # type: ignore[arg-type]

    res = seeded_client.post(
        "/api/cycles/2026-08/lines/CHF/ai-guidance",
        json={"entry_source": "hm_monitoring_chart"},
        headers={**HM_HEADERS, "x-user-id": "error.user@example.com"},
    )
    assert res.status_code == 503
    captured = capsys.readouterr().out.strip().splitlines()
    events = [json.loads(line) for line in captured if "btp.llm_usage.v1" in line]
    assert len(events) == 1
    assert events[0]["outcome"] == "error"
    assert events[0]["llm_endpoint"] == "responses"
    assert "error.user@example.com" not in json.dumps(events[0])


def test_extract_token_usage_normalizes_responses_and_bedrock_shapes():
    responses_usage = extract_token_usage(
        {
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 250,
                "total_tokens": 1250,
                "input_tokens_details": {"cached_tokens": 300},
            }
        }
    )
    assert responses_usage.input_tokens == 700
    assert responses_usage.cache_read_input_tokens == 300
    assert responses_usage.input_total_tokens == 1000
    assert responses_usage.output_tokens == 250

    bedrock_usage = extract_token_usage(
        {
            "usage": {
                "inputTokens": 400,
                "outputTokens": 120,
                "cacheReadInputTokens": 200,
                "cacheWriteInputTokens": 100,
            }
        }
    )
    assert bedrock_usage.input_tokens == 400
    assert bedrock_usage.cache_read_input_tokens == 200
    assert bedrock_usage.cache_write_input_tokens == 100
    assert bedrock_usage.input_total_tokens == 700
    assert bedrock_usage.total_tokens == 820


def test_event_driven_precompute_triggered_on_bp_edit_and_recalculate(
    seeded_client: TestClient, monkeypatch
):
    monkeypatch.setenv("AI_GUIDANCE_EVENT_PRECOMPUTE", "true")
    fake_rt = FakeAgentRuntime()
    set_agent_runtime_for_testing(fake_rt)  # type: ignore[arg-type]

    # 1. BP edits GBP -> background task precomputes hm_consolidation_review guidance in DB
    sub = seeded_client.get("/api/cycles/2026-08/submission", headers=BP_HEADERS).json()
    gbp_line = next(ln for ln in sub["lines"] if ln["currency"] == "GBP")
    patch_res = seeded_client.patch(
        f"/api/submissions/{sub['submission_id']}/lines/GBP",
        json={
            "bp_value_dc": round(gbp_line["ai_baseline_dc"] * 0.85, 2),
            "reason": "Main UK payer requested 2-week settlement deferral into October.",
        },
        headers=BP_HEADERS,
    )
    assert patch_res.status_code == 200
    assert len(fake_rt.calls) >= 1

    # Opening Explain GBP from Consolidation must now be an immediate store hit (0 new calls)
    calls_before = len(fake_rt.calls)
    res = seeded_client.post(
        "/api/cycles/2026-08/lines/GBP/ai-guidance",
        json={"entry_source": "hm_consolidation_review"},
        headers=HM_HEADERS,
    )
    assert res.status_code == 200
    assert res.json()["from_store"] is True
    assert res.json()["trigger_source"] == "EVENT_PRECOMPUTE"
    assert len(fake_rt.calls) == calls_before

    # 2. Hedge Manager quick recalibration triggers background precomputation for active drilldown alerts
    recalc_res = seeded_client.post(
        "/api/predictions/recalculate",
        json={
            "origin_cycle": "2026-08",
            "company_code": "DEMO",
            "mode": "recalibrate",
            "variant": "PLAN_ORG",
            "band_method": "rms_student_t",
            "with_unlinked": True,
        },
        headers=HM_HEADERS,
    )
    assert recalc_res.status_code == 200
    assert len(fake_rt.calls) > calls_before

    mon = seeded_client.get("/api/cycles/2026-08/monitoring", headers=HM_HEADERS).json()
    drilldown_alerts = [a for a in mon["alerts"] if a["action_target"] == "drilldown"]
    assert drilldown_alerts and all(a["has_ai_guidance"] is True for a in drilldown_alerts)
