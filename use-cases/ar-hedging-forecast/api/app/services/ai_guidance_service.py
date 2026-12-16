"""HANA-persisted, event-driven AI guidance service backed by the embedded ReAct agent.

Lifecycle & design:
- Holds one process-wide ``AgentRuntime`` initialized lazily under an
  ``asyncio.Lock`` and closed during FastAPI lifespan shutdown.
- Computes a deterministic ``STATE_FINGERPRINT`` over ``(run_id, active_alerts,
  bp_state, model_name)`` and reads ``ARCF_AI_GUIDANCE`` in SAP HANA first so
  unchanged cards load instantaneously with zero token cost across Cloud Foundry
  instances and restarts.
- Runs the embedded LangGraph ReAct agent (6 HANA tools + 3 domain skills +
  structured ``DrilldownAiGuidance`` output) on cache miss, event triggers
  (new run / recalculation / BP override / submission), or manual Regenerate,
  persisting the new card to ``ARCF_AI_GUIDANCE``.
- Emits one ``btp.llm_usage.v1`` JSON line per LLM call (agent turns +
  structured-output formatter) on both success and error.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence
from weakref import WeakValueDictionary

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ..agent.models import DrilldownAiGuidance
from ..agent.runtime import AgentRuntime
from ..agent.tools import build_workbench_tools
from ..db import repository as repo
from ..integrations.service_bindings import is_aicore_bound
from ..llm_config import DEFAULT_MODEL
from ..observability.llm_usage_logging import (
    TokenUsage,
    emit_llm_usage_event,
    extract_token_usage,
)
from .alerts_service import build_risk_alerts
from .cycle_state import is_cycle_open

logger = logging.getLogger(__name__)

AGENT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "agent" / "config" / "agent.yaml"

EntrySource = Literal[
    "hm_alert_card",
    "hm_monitoring_chart",
    "hm_consolidation_review",
    "bp_submission_review",
    "auditor_review",
]

_runtime: Optional[AgentRuntime] = None
_runtime_lock = asyncio.Lock()
_key_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_precompute_semaphore = asyncio.Semaphore(2)
_main_loop: Optional[asyncio.AbstractEventLoop] = None


def register_main_event_loop(loop: Optional[asyncio.AbstractEventLoop]) -> None:
    """Remember FastAPI's event loop so sync worker threads can schedule precompute."""
    global _main_loop
    _main_loop = loop


def set_agent_runtime_for_testing(runtime: Optional[AgentRuntime]) -> None:
    """Inject or clear a fake AgentRuntime in unit tests."""
    global _runtime
    _runtime = runtime


async def get_agent_runtime() -> AgentRuntime:
    """Return the shared embedded AgentRuntime, creating it lazily on first use."""
    global _runtime
    if _runtime is not None:
        return _runtime
    async with _runtime_lock:
        if _runtime is None:
            _runtime = await AgentRuntime.create(
                AGENT_CONFIG_PATH,
                extra_tools=build_workbench_tools(),
            )
    return _runtime


async def close_agent_runtime() -> None:
    """Close the shared AgentRuntime cleanly on FastAPI shutdown."""
    global _runtime
    async with _runtime_lock:
        if _runtime is not None:
            await _runtime.aclose()
            _runtime = None


def is_ai_precompute_enabled() -> bool:
    """Return True when background event-driven precomputation should execute."""
    flag = os.getenv("AI_GUIDANCE_EVENT_PRECOMPUTE", "true").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if _runtime is not None:
        return True
    # AI is available only when an AI Core service binding is present.
    return is_aicore_bound()


def _key_lock(lock_key: str) -> asyncio.Lock:
    lock = _key_locks.get(lock_key)
    if lock is None:
        lock = asyncio.Lock()
        _key_locks[lock_key] = lock
    return lock


def _active_model_name() -> str:
    if _runtime is not None:
        return _runtime.config.model.name
    return os.getenv("LLM_MODEL", DEFAULT_MODEL)


def _compute_cycle_alerts_for_currency(
    run: Dict[str, Any],
    currency: str,
    sub: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Compute active deterministic risk alerts relevant to this currency & cycle."""
    cycle = run["origin_cycle"]
    h1_lines = repo.get_forecast_lines(run["run_id"], horizon=1)
    is_open = is_cycle_open(run, sub)
    all_h1_hist = [
        r
        for r in repo.get_all_latest_h1_lines(run["company_code"])
        if not (is_open and r["origin_cycle"] >= cycle)
    ]
    alerts = build_risk_alerts(
        run=run,
        h1_lines=h1_lines,
        submission=sub,
        all_h1_history=all_h1_hist,
    )
    ccy = currency.upper()
    return [a for a in alerts if a["currency"] in (ccy, "ALL", "ALL_FX")]


def compute_state_fingerprint(
    *,
    run_id: str,
    currency: str,
    sub: Optional[Dict[str, Any]],
    relevant_alerts: Sequence[Dict[str, Any]],
    model_name: str,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of all state affecting AI guidance."""
    ccy = currency.upper()
    sub_line = (
        next((ln for ln in sub["lines"] if ln["currency"] == ccy), None)
        if sub
        else None
    )
    payload = {
        "run_id": run_id,
        "currency": ccy,
        "model": model_name,
        "submission_status": sub["status"] if sub else None,
        "submission_version": sub["version_no"] if sub else 0,
        "bp_value_dc": round(float(sub_line["bp_value_dc"]), 2) if sub_line else None,
        "bp_is_edited": bool(sub_line["is_edited"]) if sub_line else False,
        "bp_reason": (sub_line.get("bp_reason") or "").strip() if sub_line else "",
        "alerts": sorted(
            [
                {
                    "id": a["id"],
                    "severity": a["severity"],
                    "category": a["category"],
                    "baseline_vs_current": a["baseline_vs_current"],
                }
                for a in relevant_alerts
            ],
            key=lambda x: x["id"],
        ),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_investigation_prompt(
    *,
    cycle: str,
    company_code: str,
    currency: str,
    target_role: str,
    entry_source: str,
    focus_alert: Optional[Dict[str, Any]],
    focus_alert_title: Optional[str],
    focus_alert_category: Optional[str],
    relevant_alerts: Sequence[Dict[str, Any]],
) -> str:
    """Build the structured investigation request passed to the ReAct agent."""
    skills_hint = ["treasury-risk-diagnosis", "ar-forecast-language-guardrails"]
    if entry_source in ("hm_consolidation_review", "bp_submission_review") or any(
        a["category"] == "LARGE_BP_OVERRIDE" for a in relevant_alerts
    ):
        skills_hint.append("bp-override-review")

    alert_lines = (
        "\n".join(
            f"- [{a['severity']}] {a['id']} ({a['category']}): {a['title']} — {a['signal']}"
            for a in relevant_alerts
        )
        or "- None"
    )
    if focus_alert:
        focus_block = (
            f"Focus Alert Clicked by User:\n"
            f"- ID: {focus_alert['id']}\n"
            f"- Category: {focus_alert['category']}\n"
            f"- Severity: {focus_alert['severity']}\n"
            f"- Title: {focus_alert['title']}\n"
            f"- Signal: {focus_alert['signal']}"
        )
    elif focus_alert_title:
        focus_block = (
            f"Focus Alert Clicked by User:\n"
            f"- Category: {focus_alert_category or 'UNKNOWN'}\n"
            f"- Title: {focus_alert_title}"
        )
    else:
        focus_block = "Focus Alert Clicked by User: None (general currency review)"

    return (
        f"Investigate currency {currency.upper()} for cycle {cycle} (entity {company_code}) "
        f"for caller role '{target_role}' entering from '{entry_source}'.\n\n"
        f"{focus_block}\n\n"
        f"Active alerts touching {currency.upper()} or entity {company_code}:\n{alert_lines}\n\n"
        f"Required investigation steps:\n"
        f"1. Call `load_skill(skill_names={json.dumps(skills_hint)})` together with your HANA "
        f"data investigation tools (`get_currency_forecast_snapshot`, "
        f"`analyze_currency_accuracy_history`, `analyze_payer_concentration`, "
        f"`inspect_bp_submission_and_overrides`, and `inspect_sales_plan_and_bank_evidence` "
        f"when relevant).\n"
        f"2. Perform all analytical checks yourself (bias direction, 3-month vs full-history "
        f"trend, P10-P90 coverage, legacy baseline comparison, Top 1/3/4 payer concentration, "
        f"committed vs unordered source split, variance drivers, EUR materiality, and BP edit "
        f"coherence).\n"
        f"3. Deliver a concise, business-English diagnosis with verified numbers: what looks "
        f"healthy, what needs attention, confirmed root causes, concrete human decisions/next "
        f"steps (never ask the user to compute metrics you already checked), and a final "
        f"role-specific recommendation."
    )


def _extract_trace_metadata(messages: Sequence[BaseMessage]) -> tuple[List[str], List[str]]:
    """Extract ordered unique tool names and loaded skill names from agent messages."""
    tools_used: List[str] = []
    skills_used: List[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                name = str(call.get("name") or "")
                if name and name not in tools_used:
                    tools_used.append(name)
                if name == "load_skill":
                    args = call.get("args") or {}
                    for sn in args.get("skill_names") or []:
                        sn_str = str(sn)
                        if sn_str and sn_str not in skills_used:
                            skills_used.append(sn_str)
    return tools_used, skills_used


def _emit_turn_token_usage(
    *,
    messages: Sequence[BaseMessage],
    formatter_message: Optional[BaseMessage],
    route: str,
    method: str,
    user_id: Optional[str],
    actor_type: Optional[str],
    client_host: Optional[str],
    model: str,
    latency_ms: int,
    correlation_id: Optional[str],
) -> None:
    """Emit one btp.llm_usage.v1 event per AIMessage in the current turn."""
    # Only count AIMessages after the last HumanMessage (safe when HANA memory is enabled later)
    last_human_idx = -1
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage):
            last_human_idx = idx
    turn_ai_messages = [
        msg
        for msg in messages[last_human_idx + 1 :]
        if isinstance(msg, AIMessage)
    ]
    if formatter_message is not None and isinstance(formatter_message, AIMessage):
        turn_ai_messages.append(formatter_message)

    if not turn_ai_messages:
        emit_llm_usage_event(
            route=route,
            method=method,
            user_id=user_id,
            actor_type=actor_type,
            client_host=client_host,
            provider="sap-ai-core",
            model=model,
            llm_endpoint="responses",
            outcome="success",
            latency_ms=latency_ms,
            correlation_id=correlation_id,
        )
        return

    per_call_ms = max(int(latency_ms / len(turn_ai_messages)), 1)
    for ai_msg in turn_ai_messages:
        usage = extract_token_usage(ai_msg)
        emit_llm_usage_event(
            route=route,
            method=method,
            user_id=user_id,
            actor_type=actor_type,
            client_host=client_host,
            provider="sap-ai-core",
            model=model,
            llm_endpoint="responses",
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens,
            cache_write_input_tokens=usage.cache_write_input_tokens,
            input_total_tokens=usage.input_total_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
            outcome="success",
            latency_ms=per_call_ms,
            correlation_id=correlation_id,
        )


def _format_api_response(
    *,
    stored: Dict[str, Any],
    from_store: bool,
    focus_alert_title: Optional[str],
    active_alerts_count: int,
) -> Dict[str, Any]:
    return {
        "guidance_id": stored["guidance_id"],
        "guidance": stored["guidance"],
        "model": stored["model_name"],
        "from_store": from_store,
        "trigger_source": stored["trigger_source"],
        "generated_at": stored["created_at"],
        "latency_ms": stored.get("latency_ms"),
        "tools_used": stored.get("tools_used", []),
        "skills_used": stored.get("skills_used", []),
        "context": {
            "cycle": stored["origin_cycle"],
            "company_code": stored["company_code"],
            "currency": stored["currency"],
            "role": stored["target_role"],
            "entry_source": stored["entry_source"],
            "focus_alert_id": None if stored["focus_alert_id"] == "NONE" else stored["focus_alert_id"],
            "focus_alert_title": focus_alert_title,
            "active_alerts_count": active_alerts_count,
        },
    }


async def get_or_generate_ai_guidance(
    *,
    cycle: str,
    currency: str,
    target_role: str,
    entry_source: EntrySource,
    company_code: Optional[str] = None,
    focus_alert_id: Optional[str] = None,
    focus_alert_category: Optional[str] = None,
    focus_alert_title: Optional[str] = None,
    force_refresh: bool = False,
    trigger_source: str = "ON_DEMAND",
    actor_user: str = "system",
    route: str = "/api/cycles/{cycle}/lines/{currency}/ai-guidance",
    method: str = "POST",
    request_user_id: Optional[str] = None,
    actor_type: Optional[str] = None,
    client_host: Optional[str] = None,
    correlation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Return HANA-persisted AI guidance if current, else invoke the ReAct agent and save."""
    ccy = currency.upper()
    run = repo.get_latest_run(cycle, company_code)
    if not run:
        raise KeyError(f"Forecast cycle '{cycle}' not found")
    lines = repo.get_forecast_lines(run["run_id"], currency=ccy)
    if not lines:
        raise KeyError(f"Currency '{ccy}' not found in cycle '{cycle}'")

    co = run["company_code"]
    sub = repo.get_current_submission(cycle, co)
    relevant_alerts = _compute_cycle_alerts_for_currency(run, ccy, sub)
    focus_alert = (
        next((a for a in relevant_alerts if a["id"] == focus_alert_id), None)
        if focus_alert_id
        else None
    )
    resolved_alert_id = (focus_alert["id"] if focus_alert else focus_alert_id) or "NONE"
    resolved_alert_title = (
        focus_alert["title"] if focus_alert else focus_alert_title
    )

    model_name = _active_model_name()
    fingerprint = compute_state_fingerprint(
        run_id=run["run_id"],
        currency=ccy,
        sub=sub,
        relevant_alerts=relevant_alerts,
        model_name=model_name,
    )

    lock_key = f"{run['run_id']}:{ccy}:{target_role}:{entry_source}:{resolved_alert_id}"
    async with _key_lock(lock_key):
        if not force_refresh:
            existing = repo.get_latest_ai_guidance(
                run_id=run["run_id"],
                currency=ccy,
                target_role=target_role,
                entry_source=entry_source,
                focus_alert_id=resolved_alert_id,
                state_fingerprint=fingerprint,
            )
            if existing is not None:
                return _format_api_response(
                    stored=existing,
                    from_store=True,
                    focus_alert_title=resolved_alert_title,
                    active_alerts_count=len(relevant_alerts),
                )

        runtime = await get_agent_runtime()
        model_name = runtime.config.model.name
        # Recompute fingerprint in case config loaded a different model name than env default
        fingerprint = compute_state_fingerprint(
            run_id=run["run_id"],
            currency=ccy,
            sub=sub,
            relevant_alerts=relevant_alerts,
            model_name=model_name,
        )

        prompt = _build_investigation_prompt(
            cycle=cycle,
            company_code=co,
            currency=ccy,
            target_role=target_role,
            entry_source=entry_source,
            focus_alert=focus_alert,
            focus_alert_title=resolved_alert_title,
            focus_alert_category=focus_alert_category,
            relevant_alerts=relevant_alerts,
        )

        effective_trigger = (
            "MANUAL_REGENERATE" if force_refresh else trigger_source
        )
        start_time = time.perf_counter()
        try:
            result = await runtime.ainvoke(
                prompt,
                context_id=f"guidance:{run['run_id']}:{ccy}:{target_role}:{resolved_alert_id}"[:256],
                response_model=DrilldownAiGuidance,
            )
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            _emit_turn_token_usage(
                messages=result.messages,
                formatter_message=result.formatter_message,
                route=route,
                method=method,
                user_id=request_user_id or actor_user,
                actor_type=actor_type,
                client_host=client_host,
                model=model_name,
                latency_ms=latency_ms,
                correlation_id=correlation_id,
            )
        except Exception:
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            zero = TokenUsage()
            emit_llm_usage_event(
                route=route,
                method=method,
                user_id=request_user_id or actor_user,
                actor_type=actor_type,
                client_host=client_host,
                provider="sap-ai-core",
                model=model_name,
                llm_endpoint="responses",
                input_tokens=zero.input_tokens,
                cached_input_tokens=zero.cached_input_tokens,
                cache_read_input_tokens=zero.cache_read_input_tokens,
                cache_write_input_tokens=zero.cache_write_input_tokens,
                input_total_tokens=zero.input_total_tokens,
                output_tokens=zero.output_tokens,
                total_tokens=zero.total_tokens,
                outcome="error",
                latency_ms=latency_ms,
                correlation_id=correlation_id,
            )
            raise

        parsed = result.output_parsed
        if isinstance(parsed, DrilldownAiGuidance):
            guidance_dict = parsed.model_dump()
        elif isinstance(parsed, dict):
            guidance_dict = DrilldownAiGuidance.model_validate(parsed).model_dump()
        else:
            raise RuntimeError("Agent did not return a valid DrilldownAiGuidance object")

        tools_used, skills_used = _extract_trace_metadata(result.messages)
        saved = repo.save_ai_guidance(
            run_id=run["run_id"],
            origin_cycle=cycle,
            company_code=co,
            currency=ccy,
            target_role=target_role,
            entry_source=entry_source,
            focus_alert_id=resolved_alert_id,
            state_fingerprint=fingerprint,
            model_name=model_name,
            trigger_source=effective_trigger,
            guidance=guidance_dict,
            tools_used=tools_used,
            skills_used=skills_used,
            latency_ms=latency_ms,
            created_by=actor_user,
        )
        return _format_api_response(
            stored=saved,
            from_store=False,
            focus_alert_title=resolved_alert_title,
            active_alerts_count=len(relevant_alerts),
        )


# ---------------------------------------------------------------------------
# Event-Driven Background Precomputation
# ---------------------------------------------------------------------------


async def precompute_cycle_alerts_guidance(
    cycle: str,
    company_code: Optional[str] = None,
    *,
    force_refresh: bool = False,
    actor_user: str = "system:event-trigger",
) -> List[Dict[str, Any]]:
    """Precompute and store HANA AI guidance cards for all active drilldown alerts in a cycle."""
    if not is_ai_precompute_enabled():
        logger.info("Skipping AI guidance precompute for cycle %s (AI Core not configured)", cycle)
        return []

    run = repo.get_latest_run(cycle, company_code)
    if not run:
        return []
    co = run["company_code"]
    sub = repo.get_current_submission(cycle, co)
    h1_lines = repo.get_forecast_lines(run["run_id"], horizon=1)
    is_open = is_cycle_open(run, sub)
    all_h1_hist = [
        r
        for r in repo.get_all_latest_h1_lines(run["company_code"])
        if not (is_open and r["origin_cycle"] >= cycle)
    ]
    alerts = build_risk_alerts(
        run=run,
        h1_lines=h1_lines,
        submission=sub,
        all_h1_history=all_h1_hist,
    )
    drilldown_alerts = [
        a for a in alerts if a["action_target"] == "drilldown" and a["currency"] not in ("ALL", "ALL_FX")
    ]
    if not drilldown_alerts:
        return []

    async def _run_one(alert: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        async with _precompute_semaphore:
            try:
                return await get_or_generate_ai_guidance(
                    cycle=cycle,
                    currency=alert["currency"],
                    target_role="hedge_manager",
                    entry_source="hm_alert_card",
                    company_code=co,
                    focus_alert_id=alert["id"],
                    focus_alert_category=alert["category"],
                    focus_alert_title=alert["title"],
                    force_refresh=force_refresh,
                    trigger_source="EVENT_PRECOMPUTE",
                    actor_user=actor_user,
                    route="/internal/events/precompute-cycle-alerts",
                    method="INTERNAL",
                    actor_type="system",
                )
            except Exception as exc:
                logger.warning(
                    "Event precompute failed for %s/%s (%s): %s",
                    cycle,
                    alert["currency"],
                    alert["id"],
                    exc,
                )
                return None

    results = await asyncio.gather(*(_run_one(a) for a in drilldown_alerts))
    return [r for r in results if r is not None]


async def precompute_bp_override_guidance(
    cycle: str,
    company_code: str,
    currencies: Sequence[str],
    *,
    actor_user: str = "system:bp-event",
) -> List[Dict[str, Any]]:
    """Precompute HANA AI guidance for currencies touched by a BP edit or submission."""
    if not is_ai_precompute_enabled():
        return []

    unique_ccys = list(dict.fromkeys(c.upper() for c in currencies if c))
    if not unique_ccys:
        return []

    async def _run_one(ccy: str) -> Optional[Dict[str, Any]]:
        async with _precompute_semaphore:
            try:
                return await get_or_generate_ai_guidance(
                    cycle=cycle,
                    currency=ccy,
                    target_role="hedge_manager",
                    entry_source="hm_consolidation_review",
                    company_code=company_code,
                    force_refresh=False,
                    trigger_source="EVENT_PRECOMPUTE",
                    actor_user=actor_user,
                    route="/internal/events/precompute-bp-override",
                    method="INTERNAL",
                    actor_type="system",
                )
            except Exception as exc:
                logger.warning(
                    "BP-override precompute failed for %s/%s: %s",
                    cycle,
                    ccy,
                    exc,
                )
                return None

    results = await asyncio.gather(*(_run_one(c) for c in unique_ccys))
    return [r for r in results if r is not None]


def trigger_cycle_alerts_precompute_from_thread(
    cycle: str,
    company_code: Optional[str] = None,
) -> None:
    """Safely schedule event-driven alert precomputation from a background worker thread."""
    if not is_ai_precompute_enabled():
        return
    if _main_loop is not None and _main_loop.is_running():
        asyncio.run_coroutine_threadsafe(
            precompute_cycle_alerts_guidance(cycle, company_code),
            _main_loop,
        )
    else:
        logger.debug(
            "No running FastAPI event loop available to schedule thread precompute for %s",
            cycle,
        )


def trigger_bp_override_precompute_from_thread(
    cycle: str,
    company_code: str,
    currencies: Sequence[str],
) -> None:
    """Schedule BP-override guidance precompute from a worker thread.

    The chat assistant runs its write tools in a worker thread (LangGraph runs
    synchronous tools in an executor). This mirrors what the submission
    routers do with ``BackgroundTasks`` after a line edit or a submit, so the
    Hedge Manager finds fresh AI guidance whichever way the BP made the change.

    Args:
        cycle: Forecast cycle of the edited submission.
        company_code: Company code of the edited submission.
        currencies: Currencies whose line changed.
    """
    if not is_ai_precompute_enabled() or not currencies:
        return
    if _main_loop is not None and _main_loop.is_running():
        asyncio.run_coroutine_threadsafe(
            precompute_bp_override_guidance(cycle, company_code, list(currencies)),
            _main_loop,
        )
    else:
        logger.debug(
            "No running FastAPI event loop available to schedule BP-override precompute for %s",
            cycle,
        )
