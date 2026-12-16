# Joule Chat Assistant (role-scoped)

## What it is

A chat assistant inside the AR Cash Forecast Workbench. The user opens it
with the **Joule diamond button** next to the notifications bell. A floating
panel appears ("How can I help?") where the user can ask about a customer, a
forecast, a submission, the workflow or the controls.

It is **one agent** (the LangGraph ReAct runtime in `api/app/agent/`, the same
one that produces the AI guidance card). Its scope depends on the **role of
the user who calls it**:

| Role | What the assistant helps with | Can change data? |
|---|---|---|
| Business Partner (BP) | Their entity's forecast, customers, submission readiness, Hedge Manager messages | Yes, after confirmation: change or reset a line, submit, start a revision, reply |
| Hedge Manager (HM) | All entities: consolidation, risk alerts, BP overrides, accuracy, audit trail | Yes, after confirmation: approve, request changes, send a reminder, recalibrate, reply |
| Auditor | Independent evidence: accuracy AI vs BP vs actual, override outcomes, audit trail, model runs | No (read-only, no action tools) |

## Inputs and outputs

- **Input:** a free-text question (any language) and, automatically, the
  screen the user is on (route, selected cycle, company code).
- **Output:** a streamed answer in Markdown, the list of checks the assistant
  ran ("Reading the consolidation", "Checking past accuracy"...), and for
  actions a **confirmation card** (Confirm / Cancel). After a confirmed
  action the workbench screens refresh.

## How each role is limited (defence in layers)

1. **Identity from the server only.** Role and company codes come from the
   signed-in user (`require_user`: XSUAA token, or the demo role header in
   local/public mode). Nothing in the request body or model output can widen
   them. The page context is a hint and is validated by strict patterns.
2. **One tool set per role.** `tools_for_role(role)` in
   `api/app/agent/tools/registry.py` decides which tools the model of each
   role is given. The model never sees another role's tools.
3. **Per-tool role guard.** Every tool is wrapped in `role_tool(...)`
   (`api/app/agent/tools/common.py`), which calls
   `authz.require_tool_role`. A tool refuses to run for a role that is not
   allowed, also when a confirmed action runs one turn later. Write tools also
   need a signed-in caller (background jobs can only read).
4. **Company-code scope.** Tools pass the requested company code through
   `authz.scoped_tool_company_code`. A Business Partner can only read their own
   company codes, and a missing code defaults to their own code, never to "any
   company". Account and bank-evidence queries filter by `COMPANY_CODE`.
   Sales-organisation plan rows (`ARCF_ORG_DETAIL`) are filtered by company code
   too; the tool that reads them is limited to HM and Auditor.
5. **Skills per role.** `ROLE_SKILLS` in `api/app/agent/roles/__init__.py`
   limits the skill catalogue and `load_skill` of each role.
6. **Conversations per user and role.** The stored conversation id is
   `chat:<role>:<sha256(user id)[:24]>:<session>`, built on the server. Another
   user or another role cannot reach it; switching role starts a new one.
7. **Write actions only after confirmation.** Write tools are listed in the
   role runtime's `approvals.tools`. The graph stops before running them and
   the UI shows a card built by `describe_action` from the **tool arguments**
   (not from model text). Only "Confirm" runs the tool. It calls the same
   repository function as the matching API route (same workflow checks, same
   audit event) and adds an `ASSISTANT_ACTION_CONFIRMED` audit event. Line
   edits made this way have `edit_source = ASSISTANT`. This also protects
   against instructions hidden in data written by other users (override
   reasons, comments, notification messages).
8. **Role prompt.** Each role has a prompt block (`api/app/agent/roles/*.md`)
   with its mission, what it may see and which actions it may propose; out of
   scope requests are answered with "this is handled by role X".

## Tool matrix

R = read, W = write (needs confirmation). Generated from `role_tool_matrix()`.

| Tool | Type | BP | HM | Auditor |
|---|---|---|---|---|
| `analyze_currency_accuracy_history` | R | yes | yes | yes |
| `analyze_payer_concentration` | R | yes | yes | yes |
| `approve_submission` | W | - | yes | - |
| `check_submission_readiness` | R | yes | - | - |
| `find_customers` | R | yes | yes | yes |
| `get_accuracy_audit` | R | - | yes | yes |
| `get_active_risk_alerts` | R | yes | yes | yes |
| `get_consolidation_overview` | R | - | yes | yes |
| `get_currency_drilldown` | R | yes | yes | yes |
| `get_currency_forecast_snapshot` | R | yes | yes | yes |
| `get_customer_payment_history` | R | yes | yes | yes |
| `get_customer_profile` | R | yes | yes | yes |
| `get_cycle_monitoring_summary` | R | yes | yes | yes |
| `get_model_run_history` | R | - | yes | yes |
| `get_recalc_job_status` | R | - | yes | yes |
| `get_submission` | R | yes | yes | yes |
| `inspect_bp_submission_and_overrides` | R | yes | yes | yes |
| `inspect_sales_plan_and_bank_evidence` | R | - | yes | yes |
| `list_my_notifications` | R | yes | yes | - |
| `open_page` | R | yes | yes | yes |
| `propose_line_override` | W | yes | - | - |
| `query_audit_trail` | R | - | yes | yes |
| `reject_submission` | W | - | yes | - |
| `reply_to_notification` | W | yes | yes | - |
| `reset_line_to_ai` | W | yes | - | - |
| `send_nudge` | W | - | yes | - |
| `start_revision` | W | yes | - | - |
| `submit_forecast` | W | yes | - | - |
| `trigger_recalculate` | W | - | yes | - |

Plus `load_skill` for every role. "yes" for BP always means "own company
codes only".

Deliberately not available in the chat (the assistant offers `open_page`
instead): Treasury export (file download), Treasury acknowledge, Excel
import, demo reset.

Customer questions use two sources, both filtered by company code:
`ARCF_DRILLDOWN_ITEMS` (largest open-invoice accounts: open amount, predicted
receipt, average delay) and `ARCF_DP_INVOICE` (cleared root invoices: days to
pay = clearing date - posting date, read only up to the cut-off date of the
cycle). Customers are passed to the language model by account id only — display
names in `ARCF_DP_CUSTOMER_MASTER` are added exclusively in the UI (see
[customer-names.md](customer-names.md)).

## Prompt layout and prompt caching

The model input is ordered from the most stable to the least stable part, so
the provider's prompt cache is reused on every call:

| # | Block | Where | Changes |
|---|---|---|---|
| 0 | Tool definitions of the role (sorted by name) | `bind_tools` | Never within a role |
| 1 | Fixed system prompt: base instructions -> role block -> role skill catalogue | `AgentRuntime.system_prompt`, built once | Only on deploy |
| 2 | Session context: user display name, role, company codes, visible cycles with status | First conversation message, id `pinned:session-context`, stored once per session | Once per session |
| 3 | Conversation history | `ARCF_AGENT_MEMORY` | Only grows at the end |
| 4 | Page context: route, cycle, company code | `<page_context>` block in front of the current message | Every turn, but last |

The session context is never trimmed or summarized (`PINNED_ID_PREFIX` in
`runtime.py`). It is a snapshot, so the base prompt tells the model to check a
status with a tool before answering about it or proposing an action.

Measured with `gpt-6-luna`: from the second model call of a turn on, the whole
prefix is read from cache (e.g. `cache_read_input_tokens` 2715 -> 3211 ->
6109 with 3 uncached input tokens), visible in the `btp.llm_usage.v1` logs.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/assistant/sessions` | Start a conversation for the active role; returns `session_id` |
| POST | `/api/assistant/chat` | One turn, answered as `text/event-stream` |
| DELETE | `/api/assistant/sessions/{session_id}` | Forget the conversation |

Chat request body:

```json
{
  "session_id": "32 hex characters",
  "message": "Which entities have not submitted yet?",
  "decision": null,
  "page_context": {"route": "/hm/monitoring", "cycle": "2026-08", "company_code": "DEMO"}
}
```

`decision` is `"approve"` or `"reject"` when the user answers a card.

SSE events (`api/app/services/assistant_service.py`):

| Event | Data |
|---|---|
| `progress` | `{tool, label, status: running\|done\|error}` |
| `token` | `{text}` piece of the answer |
| `confirmation` | `{text, cards: [{tool, title, details: [{label, value}]}]}` |
| `action_result` | `{tool, ok, message}` (`cancelled: true` when the user cancelled) |
| `client_action` | `{type: "navigate", path}` |
| `final` | `{text, tools_used}` |
| `error` | `{message}` |
| `done` | `{}` |

A `: keep-alive` comment is sent every 15 s. The response sets
`X-Accel-Buffering: no`.

## Configuration

`api/app/agent/config/chat.yaml` (base prompt, model, memory, summarization,
recursion limit). Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `gpt-6-luna` | Gen AI Hub model (shared with the guidance card) |
| `ASSISTANT_REASONING_EFFORT` | `low` | Reasoning effort of the chat model |
| `ASSISTANT_MEMORY_BACKEND` | `hana` | `hana` = table `ARCF_AGENT_MEMORY` (created automatically, honours `HANA_SCHEMA`); `memory` = in-process (tests, local runs without HANA) |

## Files

Backend
- `api/app/routers/assistant.py`: endpoints.
- `api/app/services/assistant_service.py`: sessions, conversation id, SSE mapping, token logging.
- `api/app/models/assistant.py`: request/response models with validation patterns.
- `api/app/agent/chat_runtime.py`: one `AgentRuntime` per role (shared model and memory).
- `api/app/agent/context.py`: system prompt, session context and page context builders.
- `api/app/agent/roles/`: role prompt blocks and skill allowlists.
- `api/app/agent/runtime.py`: fixed system prompt, pinned messages, `astream`, approval decisions.
- `api/app/agent/tools/`: tool package (`registry.py` decides the role tool sets).
- `api/app/agent/agent_skills/workbench-user-guide`, `audit-evidence-review`: new skills.
- `api/app/authz.py`: `agent_company_scope`, `require_tool_role`, `scoped_tool_company_code`.
- `api/app/services/{monitoring,consolidation,submission,audit,customer}_service.py`: payload logic shared by screens and tools.

Frontend
- `ui/src/App.tsx`: Joule toggle in the ShellBar `assistant` slot.
- `ui/src/assistant/AssistantPanel.tsx`, `useAssistantChat.ts`, `ActionConfirmCard.tsx`,
  `MarkdownMessage.tsx`, `markdown.ts`, `sse.ts`, `assistantApi.ts`, `assistant.css`.

## Key code

Role tool set (registry):

```python
def tools_for_role(role: AppRole) -> List[BaseTool]:
    allowed = [t for t in CHAT_TOOLS if role in tool_roles(t)]
    return sorted(allowed, key=lambda t: t.name)
```

Per-tool guard:

```python
@tool
@role_tool(HM_ONLY, write=True)
def approve_submission(cycle: str, company_code: str) -> str:
    ...
```

Role runtime (write tools need approval):

```python
AgentRuntime(
    role_config(config, role),          # approvals.tools = write tools of the role
    model, SkillLoader(..., ROLE_SKILLS[role]), mcp, memory,
    extra_tools=tools_for_role(role),
    prompt_prefix=build_system_prompt(config.base_prompt, role),
)
```

## How to test

Unit tests (no LLM call, scripted model, seeded SQLite):

```bash
PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_assistant_scoping.py tests/unit/test_assistant_context.py tests/unit/test_assistant_chat.py -q
```

```bash
cd ui && npm test
```

Manual test with the real model, without touching SAP HANA: run the API with
`TEST_DATABASE_URL=sqlite:///<file>`, `AUTH_MODE=public`,
`ASSISTANT_MEMORY_BACKEND=memory` and the AI Core binding (`vcap-local.json`),
seed it with `api/scripts/seed_hana.py` (`seed_from_cache`), start the UI and
try per role:

- BP: "What is missing before I can submit my forecast?", "Change the USD
  forecast to 1,500,000 because ..." (card -> Confirm -> totals refresh).
- HM: "Which entities have not submitted yet? Send them a reminder." (card ->
  Cancel -> nothing sent).
- Auditor: "Approve the DEMO forecast" (refused) and "Did BP changes beat the
  AI?" (figures match the Oversight screen).

## Known limitations

- Sales-organisation plan detail (`ARCF_ORG_DETAIL`) is hidden from Business
  Partners in the chat, although its rows carry a company code (the
  drill-down screen shows it).
- The open currency of the drill-down dialog is not sent as page context yet
  (route, cycle and company code are).
- Payment terms (`ZFBDT`, `ZBD1T`) are used for "paid late" only when the
  source AR table has these columns; otherwise only days to pay is reported.
- Check streaming through the approuter after deploying (`X-Accel-Buffering:
  no` and keep-alives are sent).
