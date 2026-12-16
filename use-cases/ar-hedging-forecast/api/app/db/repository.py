"""Repository layer for ARCF_* tables in SAP HANA (and SQLite in unit tests).

Every read normalizes column keys to lowercase via :func:`row_to_dict`, converts
``Decimal`` values to ``float``, and converts timestamps to ISO-8601 strings.
Every write calls :func:`ensure_hana_ready` first and records immutable entries
in ``ARCF_AUDIT_LOG``.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import bindparam, text

from ..forecasting.cutoffs import is_month_end_cutoff
from .actuals import overlay_actuals
from .connection import get_engine, is_sqlite_engine, row_to_dict
from .cycle_state import CLOSED_STATUSES, closed_cycles, refuse_closed_cycle, with_cycle_state
from .schema import ensure_hana_ready
from ..fx.reporting import reporting_currency

# Currency listed last on screen; set by the REPORTING_CURRENCY environment variable (default EUR).
REPORTING_CURRENCY = reporting_currency()


def currency_sort_key(currency: str) -> Tuple[bool, str]:
    """Order of the currencies on screen: alphabetical, with the reporting currency last.

    Args:
        currency: Currency code.

    Returns:
        Sort key.
    """
    return (currency == REPORTING_CURRENCY, currency)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _ts_param(conn, dt: Optional[datetime] = None) -> Any:
    val = dt or _utc_now()
    return val.strftime("%Y-%m-%d %H:%M:%S") if is_sqlite_engine(conn.engine) else val


def _bool_param(conn, value: bool) -> Any:
    return int(bool(value)) if is_sqlite_engine(conn.engine) else bool(value)


def _clean_value(v: Any) -> Any:
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, datetime):
        return v.isoformat() + "Z"
    return v


def _clean_row(row: Any) -> Dict[str, Any]:
    raw = row_to_dict(row)
    cleaned = {k: _clean_value(v) for k, v in raw.items()}
    for bcol in ("with_unlinked", "is_latest", "is_hedged_fx", "is_current", "is_edited", "is_read", "included_in_actuals"):
        if bcol in cleaned and cleaned[bcol] is not None:
            cleaned[bcol] = bool(cleaned[bcol])
    return cleaned


def _fetch_all(conn, sql: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    rows = conn.execute(text(sql), params or {}).mappings().all()
    return [_clean_row(r) for r in rows]


def _fetch_one(conn, sql: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    row = conn.execute(text(sql), params or {}).mappings().first()
    return _clean_row(row) if row is not None else None


def new_id() -> str:
    return str(uuid.uuid4())


class ReasonRequiredError(ValueError):
    """A BP value departs from the AI value but no business reason (>= 5 characters) was given.

    A subclass of ``ValueError`` so existing callers keep working; the API maps it to HTTP 422
    (invalid input) instead of 409 (wrong workflow state).
    """


def _round_opt(value: Optional[float]) -> Optional[float]:
    """Round to 2 decimals, keeping None as None."""
    return None if value is None else round(float(value), 2)


def invoices_differ_from_ai(ai_invoices_dc: Optional[float], bp_invoices_dc: Optional[float]) -> bool:
    """Tell whether the BP's expected invoice postings are an edit of the AI invoice forecast.

    The value is the BP's expected invoice postings for next month (open item exposure). The edited
    state is not stored; it is derived from the two values so it can never drift from them.

    Args:
        ai_invoices_dc: AI invoice forecast of the line (None when the run has none).
        bp_invoices_dc: BP's final expected invoice postings (None when not set).

    Returns:
        True when the BP set a value and it differs from the AI value by 0.01 or more, or the
        AI value is missing; False otherwise.
    """
    if bp_invoices_dc is None:
        return False
    if ai_invoices_dc is None:
        return True
    return abs(float(bp_invoices_dc) - float(ai_invoices_dc)) >= 0.01


def _revision_invoice_fields(line: Dict[str, Any]) -> Dict[str, Any]:
    """Invoice-posting fields of a submission line copied into a new revision (version v + 1).

    A value the BP set carries over unchanged. A line without a BP value but with an AI
    invoice forecast is prefilled with the AI value (source ``AI_PREFILLED``), as every other
    new draft is. This covers lines that the startup backfill marked ``NOT_ENTERED`` because
    their submission was already submitted before the invoice postings existed: without it the
    revision would start with empty invoice postings, and an empty value is never flagged at submit.

    Args:
        line: submission line as read by the repository (lower-case keys).

    Returns:
        Dict with the insert parameters ``ai_inv``, ``bp_inv``, ``inv_reason``, ``inv_src`` and
        ``inv_by``.
    """
    ai_inv = line.get("ai_invoices_dc")
    bp_inv = line.get("bp_invoices_dc")
    if bp_inv is None and ai_inv is not None:
        return {"ai_inv": ai_inv, "bp_inv": ai_inv, "inv_reason": None, "inv_src": "AI_PREFILLED", "inv_by": None}
    return {
        "ai_inv": ai_inv,
        "bp_inv": bp_inv,
        "inv_reason": line.get("bp_invoices_reason"),
        "inv_src": line.get("invoices_edit_source"),
        "inv_by": line.get("invoices_edited_by"),
    }


def write_audit_event(
    conn,
    *,
    origin_cycle: str,
    company_code: str,
    actor_user: str,
    actor_role: str,
    action: str,
    entity_type: str,
    entity_id: str,
    payload: Dict[str, Any],
) -> str:
    """Append an immutable entry to ARCF_AUDIT_LOG inside the active transaction."""
    audit_id = new_id()
    conn.execute(
        text(
            """
            INSERT INTO "ARCF_AUDIT_LOG" (
                "AUDIT_ID", "CREATED_AT", "ORIGIN_CYCLE", "COMPANY_CODE",
                "ACTOR_USER", "ACTOR_ROLE", "ACTION", "ENTITY_TYPE",
                "ENTITY_ID", "PAYLOAD_JSON"
            ) VALUES (
                :audit_id, :created_at, :origin_cycle, :company_code,
                :actor_user, :actor_role, :action, :entity_type,
                :entity_id, :payload_json
            )
            """
        ),
        {
            "audit_id": audit_id,
            "created_at": _ts_param(conn),
            "origin_cycle": origin_cycle,
            "company_code": company_code,
            "actor_user": actor_user,
            "actor_role": actor_role,
            "action": action,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "payload_json": json.dumps(payload, default=str),
        },
    )
    return audit_id


def record_assistant_action(
    *,
    origin_cycle: str,
    company_code: str,
    actor_user: str,
    actor_role: str,
    tool_name: str,
    arguments: Dict[str, Any],
    outcome: str,
) -> str:
    """Log that a user confirmed an action proposed by the AI chat assistant.

    The business change itself (line edit, approval, nudge...) is logged by
    its own repository function. This extra ``ASSISTANT_ACTION_CONFIRMED``
    event lets an Auditor see which changes were made through the assistant.

    Args:
        origin_cycle: Cycle of the action (``"-"`` when not tied to a cycle).
        company_code: Company code of the action (``"*"`` when global).
        actor_user: Display name of the user who confirmed.
        actor_role: Active role of that user.
        tool_name: Assistant tool that ran (e.g. ``approve_submission``).
        arguments: Tool arguments as confirmed by the user.
        outcome: ``EXECUTED`` or ``FAILED: <reason>``.

    Returns:
        The new audit event id.
    """
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        return write_audit_event(
            conn,
            origin_cycle=origin_cycle,
            company_code=company_code,
            actor_user=actor_user,
            actor_role=actor_role,
            action="ASSISTANT_ACTION_CONFIRMED",
            entity_type="ASSISTANT_ACTION",
            entity_id=new_id(),
            payload={"tool": tool_name, "arguments": arguments, "outcome": outcome, "via": "assistant"},
        )


# ---------------------------------------------------------------------------
# Cycles & Forecast Runs
# ---------------------------------------------------------------------------

def list_cycles() -> List[Dict[str, Any]]:
    """Return available forecast cycles sorted newest first, with active metadata.

    ``is_historical`` marks closed cycles: by their status, or because the month they forecast is closed in the bank.
    """
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        runs = _fetch_all(
            conn,
            """
            SELECT "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "BG", "VARIANT",
                   "BAND_METHOD", "WITH_UNLINKED", "CUTOFF_DATE", "DOWNLOAD_DATE",
                   "PLAN_ROLE", "PLAN_SNAPSHOT_DATE", "RUN_TYPE", "STATUS",
                   "IS_LATEST", "TRIGGERED_BY", "CREATED_AT"
            FROM "ARCF_FORECAST_RUNS"
            WHERE "IS_LATEST" = :is_latest
            ORDER BY "ORIGIN_CYCLE" DESC
            """,
            {"is_latest": _bool_param(conn, True)},
        )
        subs = _fetch_all(
            conn,
            """
            SELECT "ORIGIN_CYCLE", "COMPANY_CODE", "STATUS", "VERSION_NO", "SUBMISSION_ID"
            FROM "ARCF_SUBMISSIONS"
            WHERE "IS_CURRENT" = :is_current
            """,
            {"is_current": _bool_param(conn, True)},
        )
    with_cycle_state(subs)
    closed = {co: closed_cycles(co) for co in {r["company_code"] for r in runs}}
    sub_map = {(s["origin_cycle"], s["company_code"]): s for s in subs}
    result: List[Dict[str, Any]] = []
    for r in runs:
        sub = sub_map.get((r["origin_cycle"], r["company_code"]))
        if sub:
            status = sub["status"]
        elif r.get("run_type") == "HISTORICAL_AI_ONLY":
            status = "CLOSED_AI_ONLY"
        else:
            status = "DRAFT"
        result.append(
            {
                **r,
                "submission_status": status,
                "submission_version": sub["version_no"] if sub else 0,
                "submission_id": sub["submission_id"] if sub else None,
                "is_historical": status in CLOSED_STATUSES or r["origin_cycle"] in closed[r["company_code"]],
            }
        )
    return result


def get_latest_run(origin_cycle: str, company_code: Optional[str] = None) -> Optional[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = """
            SELECT "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "BG", "VARIANT",
                   "BAND_METHOD", "WITH_UNLINKED", "CUTOFF_DATE", "DOWNLOAD_DATE",
                   "PLAN_ROLE", "PLAN_SNAPSHOT_DATE", "RUN_TYPE", "STATUS",
                   "IS_LATEST", "TRIGGERED_BY", "CREATED_AT"
            FROM "ARCF_FORECAST_RUNS"
            WHERE "ORIGIN_CYCLE" = :cycle AND "IS_LATEST" = :is_latest
        """
        params: Dict[str, Any] = {
            "cycle": origin_cycle,
            "is_latest": _bool_param(conn, True),
        }
        if company_code and company_code != "*":
            sql += ' AND "COMPANY_CODE" = :company_code'
            params["company_code"] = company_code
        sql += ' ORDER BY "CREATED_AT" DESC'
        return _fetch_one(conn, sql, params)


def list_all_runs(limit: int = 100) -> List[Dict[str, Any]]:
    """Forecast runs of all company codes for the audit view, newest cycle first.

    Args:
        limit: maximum number of runs.

    Returns:
        Run rows, with the messages about the data (DATA_WARNINGS) and the data load (LOAD_ID) they used.
    """
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        rows = _fetch_all(
            conn,
            """
            SELECT "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "BG", "VARIANT",
                   "BAND_METHOD", "WITH_UNLINKED", "CUTOFF_DATE", "DOWNLOAD_DATE",
                   "PLAN_ROLE", "PLAN_SNAPSHOT_DATE", "RUN_TYPE", "STATUS",
                   "IS_LATEST", "TRIGGERED_BY", "CREATED_AT", "DATA_WARNINGS", "LOAD_ID"
            FROM "ARCF_FORECAST_RUNS"
            ORDER BY "ORIGIN_CYCLE" DESC, "CREATED_AT" DESC
            """,
        )
        return rows[:limit]


def get_forecast_lines(
    run_id: str,
    horizon: Optional[int] = None,
    currency: Optional[str] = None,
) -> List[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = 'SELECT * FROM "ARCF_FORECAST_LINES" WHERE "RUN_ID" = :run_id'
        params: Dict[str, Any] = {"run_id": run_id}
        if horizon is not None:
            sql += ' AND "HORIZON" = :horizon'
            params["horizon"] = horizon
        if currency:
            sql += ' AND "CURRENCY" = :currency'
            params["currency"] = currency.upper()
        rows = _fetch_all(conn, sql, params)
    rows.sort(key=lambda r: (r["horizon"], currency_sort_key(r["currency"])))
    return overlay_actuals(rows)


def _mark_month_end_model(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add ``is_month_end_model`` to lines that carry the cut-off of their run; returns the same list."""
    for r in rows:
        r["is_month_end_model"] = is_month_end_cutoff(r["cutoff_date"])
    return rows


def get_all_latest_h1_lines(company_code: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return H=1 lines across all cycles' latest runs for historical accuracy tracking.

    Args:
        company_code: Restrict to one company code; ``None`` or ``"*"`` returns
            every company code (global HM/Auditor view).

    Returns:
        Forecast lines joined with run metadata, oldest cycle first. ``is_month_end_model`` marks the lines of
        the older month-end model: they are drawn, and left out of every indicator.
    """
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = """
            SELECT l.*, r."CUTOFF_DATE", r."DOWNLOAD_DATE", r."PLAN_ROLE", r."VARIANT"
            FROM "ARCF_FORECAST_LINES" l
            JOIN "ARCF_FORECAST_RUNS" r ON l."RUN_ID" = r."RUN_ID"
            WHERE r."IS_LATEST" = :is_latest AND l."HORIZON" = 1
        """
        params: Dict[str, Any] = {"is_latest": _bool_param(conn, True)}
        if company_code and company_code != "*":
            sql += ' AND r."COMPANY_CODE" = :company_code'
            params["company_code"] = company_code
        sql += ' ORDER BY l."ORIGIN_CYCLE" ASC, l."CURRENCY" ASC'
        rows = _fetch_all(conn, sql, params)
    return overlay_actuals(_mark_month_end_model(rows), with_invoices=True)


def get_all_latest_lines() -> List[Dict[str, Any]]:
    """Return all horizons across all cycles' latest runs (with ``is_month_end_model``, see above)."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        rows = _fetch_all(
            conn,
            """
            SELECT l.*, r."CUTOFF_DATE", r."DOWNLOAD_DATE", r."PLAN_ROLE", r."VARIANT"
            FROM "ARCF_FORECAST_LINES" l
            JOIN "ARCF_FORECAST_RUNS" r ON l."RUN_ID" = r."RUN_ID"
            WHERE r."IS_LATEST" = :is_latest
            ORDER BY l."ORIGIN_CYCLE" ASC, l."HORIZON" ASC, l."CURRENCY" ASC
            """,
            {"is_latest": _bool_param(conn, True)},
        )
    return overlay_actuals(_mark_month_end_model(rows))


def list_company_runs(company_code: str) -> List[Dict[str, Any]]:
    """Return every stored run of a company code, oldest cycle first.

    Args:
        company_code: Company code.

    Returns:
        Rows of ``ARCF_FORECAST_RUNS``.
    """
    ensure_hana_ready()
    with get_engine().connect() as conn:
        return _fetch_all(
            conn,
            'SELECT * FROM "ARCF_FORECAST_RUNS" WHERE "COMPANY_CODE" = :co ORDER BY "ORIGIN_CYCLE" ASC, "CREATED_AT" ASC',
            {"co": company_code},
        )


def get_lines_of_runs(run_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """Return the forecast lines of several runs with the band method and type of their run.

    Args:
        run_ids: Run ids.

    Returns:
        Lines ordered by cycle, horizon and currency.
    """
    ensure_hana_ready()
    rows: List[Dict[str, Any]] = []
    with get_engine().connect() as conn:
        for run_id in run_ids:
            rows += _fetch_all(
                conn,
                """
                SELECT l.*, r."BAND_METHOD", r."RUN_TYPE"
                FROM "ARCF_FORECAST_LINES" l
                JOIN "ARCF_FORECAST_RUNS" r ON l."RUN_ID" = r."RUN_ID"
                WHERE l."RUN_ID" = :run_id
                """,
                {"run_id": run_id},
            )
    rows.sort(key=lambda r: (r["origin_cycle"], r["horizon"], r["currency"]))
    return rows


def get_segment_bands(run_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """Return the stored ranges of the totals of several runs.

    Args:
        run_ids: Run ids.

    Returns:
        Rows of ``ARCF_FORECAST_SEGMENT_BANDS`` ordered by cycle, horizon and segment.
    """
    ensure_hana_ready()
    rows: List[Dict[str, Any]] = []
    with get_engine().connect() as conn:
        for run_id in run_ids:
            rows += _fetch_all(conn, 'SELECT * FROM "ARCF_FORECAST_SEGMENT_BANDS" WHERE "RUN_ID" = :run_id', {"run_id": run_id})
    rows.sort(key=lambda r: (r["origin_cycle"], r["horizon"], r["segment"]))
    return rows


def get_org_detail(origin_cycle: str, company_code: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return the sales plan of a cycle per sales organisation and month.

    The detail belongs to the latest run of each company code that stored it (a recalibration does not).
    Rows written before December 2026 have no run; they are returned when their company code has no newer ones.

    Args:
        origin_cycle: Forecast cycle (``YYYY-MM``).
        company_code: Restrict to one company code; ``None`` or ``"*"`` = all.

    Returns:
        Stored rows plus ``forecast_c_eur``: the layer C that is in the forecast, i.e. ``c_eur``
        without ``unsplit_eur`` (plan of organisations without recent invoices to split it).
    """
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        rows = _fetch_all(
            conn,
            """
            SELECT d.*, r."CREATED_AT" AS "RUN_CREATED_AT", r."IS_LATEST" AS "RUN_IS_LATEST"
            FROM "ARCF_ORG_DETAIL" d
            LEFT JOIN "ARCF_FORECAST_RUNS" r ON r."RUN_ID" = d."RUN_ID"
            WHERE d."ORIGIN_CYCLE" = :cycle
            ORDER BY d."HORIZON_K" ASC, d."PLAN_EUR" DESC
            """,
            {"cycle": origin_cycle},
        )
    if company_code and company_code != "*":
        rows = [r for r in rows if r.get("company_code") in (company_code, None)]
    newest: Dict[str, Tuple[str, bool, Optional[str]]] = {}
    for r in rows:
        stamp = (str(r.pop("run_created_at", None) or ""), bool(r.pop("run_is_latest", None)), r.get("run_id"))
        key = str(r.get("company_code") or "")
        newest[key] = max(newest.get(key, ("", False, None)), stamp, key=lambda v: v[:2])
    has_newer = any(key for key in newest)
    result = []
    for r in rows:
        key = str(r.get("company_code") or "")
        if (not key and has_newer) or (key and r.get("run_id") != newest[key][2]):
            continue
        r["forecast_c_eur"] = round(float(r["c_eur"]) - float(r.get("unsplit_eur") or 0.0), 2)
        result.append(r)
    return result


def get_drilldown_items(
    origin_cycle: str, currency: str, company_code: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Return the top open-item accounts of one cycle and currency.

    Args:
        origin_cycle: Forecast cycle (``YYYY-MM``).
        currency: Document currency.
        company_code: Restrict to one company code; ``None``/``"*"`` = all.
    """
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = """
            SELECT * FROM "ARCF_DRILLDOWN_ITEMS"
            WHERE "ORIGIN_CYCLE" = :cycle AND "CURRENCY" = :currency
        """
        params: Dict[str, Any] = {"cycle": origin_cycle, "currency": currency.upper()}
        if company_code and company_code != "*":
            sql += ' AND "COMPANY_CODE" = :company_code'
            params["company_code"] = company_code
        sql += ' ORDER BY "LAYER" ASC, "OPEN_AMOUNT_DC" DESC'
        return _fetch_all(conn, sql, params)


def get_customer_names(company_code: Optional[str], customer_ids: Sequence[str]) -> Dict[str, str]:
    """Return the display names of customer accounts (``ARCF_DP_CUSTOMER_MASTER``, from KNA1.NAME1).

    The names are for the screens only: agent tools must not pass them to the language model.

    Args:
        company_code: Company code of the accounts; ``None``/``"*"`` reads every company code (first name wins).
        customer_ids: Customer accounts (``KUNNR``, 10 digits).

    Returns:
        ``{customer_id: name}`` for the accounts that have a non-empty name; accounts without one are left out.
    """
    ids = sorted({str(c).strip() for c in customer_ids if c is not None and str(c).strip()})
    if not ids:
        return {}
    ensure_hana_ready()
    sql = 'SELECT "CUSTOMER_ID", "CUSTOMER_NAME" FROM "ARCF_DP_CUSTOMER_MASTER" WHERE "CUSTOMER_ID" IN :ids'
    params: Dict[str, Any] = {"ids": ids}
    if company_code and company_code != "*":
        sql += ' AND "COMPANY_CODE" = :company_code'
        params["company_code"] = company_code
    stmt = text(sql).bindparams(bindparam("ids", expanding=True))
    with get_engine().connect() as conn:
        rows = conn.execute(stmt, params).mappings().all()
    names: Dict[str, str] = {}
    for row in rows:
        r = row_to_dict(row)
        name = (r.get("customer_name") or "").strip()
        if name:
            names.setdefault(str(r["customer_id"]).strip(), name)
    return names


def get_drilldown_items_for_account(
    origin_cycle: str, account_id: str, company_code: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Return the open-item rows of one customer account across all currencies.

    Args:
        origin_cycle: Forecast cycle (``YYYY-MM``).
        account_id: Customer account (payer) identifier.
        company_code: Restrict to one company code; ``None``/``"*"`` = all.

    Returns:
        ``ARCF_DRILLDOWN_ITEMS`` rows of that account (one per currency/layer).
    """
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = """
            SELECT * FROM "ARCF_DRILLDOWN_ITEMS"
            WHERE "ORIGIN_CYCLE" = :cycle AND "ACCOUNT_ID" = :account_id
        """
        params: Dict[str, Any] = {"cycle": origin_cycle, "account_id": account_id.strip()}
        if company_code and company_code != "*":
            sql += ' AND "COMPANY_CODE" = :company_code'
            params["company_code"] = company_code
        sql += ' ORDER BY "CURRENCY" ASC, "OPEN_AMOUNT_DC" DESC'
        return _fetch_all(conn, sql, params)


def list_bank_evidence(limit: int = 200, company_code: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return the most recent bank-statement evidence rows.

    Args:
        limit: Maximum number of rows.
        company_code: Restrict to one company code; ``None``/``"*"`` = all.
    """
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = 'SELECT * FROM "ARCF_BANK_EVIDENCE"'
        params: Dict[str, Any] = {}
        if company_code and company_code != "*":
            sql += ' WHERE "COMPANY_CODE" = :company_code'
            params["company_code"] = company_code
        sql += ' ORDER BY "VALUE_DATE" DESC'
        rows = _fetch_all(conn, sql, params)
        return rows[:limit]


# ---------------------------------------------------------------------------
# Submissions & BP Edits (Immutable AI Baseline)
# ---------------------------------------------------------------------------

def get_current_submission(
    origin_cycle: str, company_code: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = 'SELECT * FROM "ARCF_SUBMISSIONS" WHERE "ORIGIN_CYCLE" = :cycle AND "IS_CURRENT" = :is_current'
        params: Dict[str, Any] = {
            "cycle": origin_cycle,
            "is_current": _bool_param(conn, True),
        }
        if company_code and company_code != "*":
            sql += ' AND "COMPANY_CODE" = :company_code'
            params["company_code"] = company_code
        sub = _fetch_one(conn, sql, params)
        if not sub:
            return None
        lines = _fetch_all(
            conn,
            'SELECT * FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid',
            {"sid": sub["submission_id"]},
        )
        lines.sort(key=lambda r: (r["horizon"], currency_sort_key(r["currency"])))
        sub["lines"] = lines
    return with_cycle_state([sub])[0]


def list_submissions_for_cycle(origin_cycle: str) -> List[Dict[str, Any]]:
    """Return current submissions across all company codes for a cycle."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        subs = _fetch_all(
            conn,
            """
            SELECT * FROM "ARCF_SUBMISSIONS"
            WHERE "ORIGIN_CYCLE" = :cycle AND "IS_CURRENT" = :is_current
            ORDER BY "COMPANY_CODE" ASC
            """,
            {"cycle": origin_cycle, "is_current": _bool_param(conn, True)},
        )
        for s in subs:
            lines = _fetch_all(
                conn,
                'SELECT * FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid',
                {"sid": s["submission_id"]},
            )
            lines.sort(key=lambda r: (r["horizon"], currency_sort_key(r["currency"])))
            s["lines"] = lines
    return with_cycle_state(subs)


def list_submission_versions(origin_cycle: str, company_code: str) -> List[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        subs = _fetch_all(
            conn,
            """
            SELECT * FROM "ARCF_SUBMISSIONS"
            WHERE "ORIGIN_CYCLE" = :cycle AND "COMPANY_CODE" = :company_code
            ORDER BY "VERSION_NO" DESC
            """,
            {"cycle": origin_cycle, "company_code": company_code},
        )
        for s in subs:
            lines = _fetch_all(
                conn,
                'SELECT * FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid',
                {"sid": s["submission_id"]},
            )
            lines.sort(key=lambda r: (r["horizon"], currency_sort_key(r["currency"])))
            s["lines"] = lines
    return with_cycle_state(subs)


def get_submission_by_id(submission_id: str) -> Optional[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sub = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_SUBMISSIONS" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        if not sub:
            return None
        lines = _fetch_all(
            conn,
            'SELECT * FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        lines.sort(key=lambda r: (r["horizon"], currency_sort_key(r["currency"])))
        sub["lines"] = lines
    return with_cycle_state([sub])[0]


def update_submission_line(
    *,
    submission_id: str,
    currency: str,
    bp_value_dc: float,
    reason: str,
    edit_source: str,
    actor_user: str,
    actor_role: str,
    horizon: int = 1,
) -> Dict[str, Any]:
    """Update a BP punctual value + mandatory reason while keeping AI_BASELINE_DC immutable."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        sub = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_SUBMISSIONS" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        if not sub:
            raise KeyError("Submission not found")
        if sub["status"] != "DRAFT":
            raise ValueError(f"Submission in status '{sub['status']}' cannot be edited")
        refuse_closed_cycle(sub)

        line = _fetch_one(
            conn,
            """
            SELECT * FROM "ARCF_SUBMISSION_LINES"
            WHERE "SUBMISSION_ID" = :sid AND "CURRENCY" = :ccy AND "HORIZON" = :h
            """,
            {"sid": submission_id, "ccy": currency.upper(), "h": horizon},
        )
        if not line:
            raise KeyError(f"Line not found for currency {currency}")

        ai_base = float(line["ai_baseline_dc"])
        delta = round(bp_value_dc - ai_base, 2)
        delta_pct = round((delta / ai_base) * 100.0, 2) if abs(ai_base) > 1e-6 else 0.0
        is_edited = abs(delta) >= 0.01

        conn.execute(
            text(
                """
                UPDATE "ARCF_SUBMISSION_LINES"
                SET "BP_VALUE_DC" = :bp_val,
                    "BP_DELTA_DC" = :delta,
                    "BP_DELTA_PCT" = :delta_pct,
                    "IS_EDITED" = :is_edited,
                    "BP_REASON" = :reason,
                    "EDIT_SOURCE" = :edit_source,
                    "EDITED_BY" = :edited_by,
                    "EDITED_AT" = :edited_at
                WHERE "SUB_LINE_ID" = :sub_line_id
                """
            ),
            {
                "bp_val": round(bp_value_dc, 2),
                "delta": delta,
                "delta_pct": delta_pct,
                "is_edited": _bool_param(conn, is_edited),
                "reason": reason.strip() if is_edited else None,
                "edit_source": edit_source if is_edited else "AI_PREFILLED",
                "edited_by": actor_user,
                "edited_at": _ts_param(conn),
                "sub_line_id": line["sub_line_id"],
            },
        )
        conn.execute(
            text(
                'UPDATE "ARCF_SUBMISSIONS" SET "UPDATED_AT" = :ts WHERE "SUBMISSION_ID" = :sid'
            ),
            {"ts": _ts_param(conn), "sid": submission_id},
        )
        write_audit_event(
            conn,
            origin_cycle=sub["origin_cycle"],
            company_code=sub["company_code"],
            actor_user=actor_user,
            actor_role=actor_role,
            action="BP_LINE_EDITED" if is_edited else "BP_LINE_RESET_TO_AI",
            entity_type="SUBMISSION_LINE",
            entity_id=line["sub_line_id"],
            payload={
                "submission_id": submission_id,
                "version_no": sub["version_no"],
                "currency": currency.upper(),
                "ai_baseline_dc": ai_base,
                "previous_bp_value_dc": line["bp_value_dc"],
                "new_bp_value_dc": round(bp_value_dc, 2),
                "bp_delta_dc": delta,
                "bp_delta_pct": delta_pct,
                "reason": reason.strip(),
                "edit_source": edit_source,
            },
        )
    return get_submission_by_id(submission_id)  # type: ignore[return-value]


def update_submission_invoices(
    *,
    submission_id: str,
    currency: str,
    bp_invoices_dc: Optional[float],
    reason: str,
    edit_source: str,
    actor_user: str,
    actor_role: str,
    horizon: int = 1,
) -> Dict[str, Any]:
    """Set the BP's final expected invoice postings for next month of one currency.

    This is the open item exposure; it never changes the cash forecast (BP_VALUE_DC).
    AI_INVOICES_DC stays untouched. Passing the AI value resets the line to the AI invoice
    forecast: the reason is cleared and the source becomes AI_PREFILLED.

    Args:
        submission_id: submission to edit (must be in DRAFT).
        currency: currency of the line.
        bp_invoices_dc: new expected invoice postings in document currency (>= 0); None only on a reset of
            a line without an AI value.
        reason: business reason; at least 5 characters when the value differs from the AI value.
        edit_source: MODAL, EXCEL_IMPORT or AI_PREFILLED (reset).
        actor_user: display name of the BP, written to the line and the audit log.
        actor_role: active role, written to the audit log.
        horizon: forecast horizon of the line (1 = next month).

    Returns:
        The submission with its lines, as :func:`get_submission_by_id` returns it.

    Raises:
        KeyError: submission or line not found.
        ValueError: submission not in DRAFT, or negative value.
        ReasonRequiredError: value differs from the AI value without a reason of 5+ characters.
    """
    if bp_invoices_dc is not None and bp_invoices_dc < 0:
        raise ValueError("Expected invoice postings cannot be negative")
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        sub = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_SUBMISSIONS" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        if not sub:
            raise KeyError("Submission not found")
        if sub["status"] != "DRAFT":
            raise ValueError(f"Submission in status '{sub['status']}' cannot be edited")
        refuse_closed_cycle(sub)

        line = _fetch_one(
            conn,
            """
            SELECT * FROM "ARCF_SUBMISSION_LINES"
            WHERE "SUBMISSION_ID" = :sid AND "CURRENCY" = :ccy AND "HORIZON" = :h
            """,
            {"sid": submission_id, "ccy": currency.upper(), "h": horizon},
        )
        if not line:
            raise KeyError(f"Line not found for currency {currency}")

        ai_inv = line.get("ai_invoices_dc")
        new_val = round(float(bp_invoices_dc), 2) if bp_invoices_dc is not None else None
        is_edited = invoices_differ_from_ai(ai_inv, new_val)
        clean_reason = (reason or "").strip()
        if is_edited and len(clean_reason) < 5:
            raise ReasonRequiredError(
                f"A reason (at least 5 characters) is required when the {currency.upper()} expected "
                "invoice postings differ from the AI invoice forecast"
            )

        conn.execute(
            text(
                """
                UPDATE "ARCF_SUBMISSION_LINES"
                SET "BP_INVOICES_DC" = :bp_inv,
                    "BP_INVOICES_REASON" = :reason,
                    "INVOICES_EDIT_SOURCE" = :edit_source,
                    "INVOICES_EDITED_BY" = :edited_by,
                    "INVOICES_EDITED_AT" = :edited_at
                WHERE "SUB_LINE_ID" = :sub_line_id
                """
            ),
            {
                "bp_inv": new_val,
                "reason": clean_reason if is_edited else None,
                "edit_source": edit_source if is_edited else "AI_PREFILLED",
                "edited_by": actor_user,
                "edited_at": _ts_param(conn),
                "sub_line_id": line["sub_line_id"],
            },
        )
        conn.execute(
            text(
                'UPDATE "ARCF_SUBMISSIONS" SET "UPDATED_AT" = :ts WHERE "SUBMISSION_ID" = :sid'
            ),
            {"ts": _ts_param(conn), "sid": submission_id},
        )
        write_audit_event(
            conn,
            origin_cycle=sub["origin_cycle"],
            company_code=sub["company_code"],
            actor_user=actor_user,
            actor_role=actor_role,
            action="BP_INVOICES_EDITED" if is_edited else "BP_INVOICES_RESET_TO_AI",
            entity_type="SUBMISSION_LINE",
            entity_id=line["sub_line_id"],
            payload={
                "submission_id": submission_id,
                "version_no": sub["version_no"],
                "currency": currency.upper(),
                "ai_invoices_dc": ai_inv,
                "previous_bp_invoices_dc": line.get("bp_invoices_dc"),
                "new_bp_invoices_dc": new_val,
                "reason": clean_reason,
                "edit_source": edit_source,
            },
        )
    return get_submission_by_id(submission_id)  # type: ignore[return-value]


def submit_submission(submission_id: str, actor_user: str, actor_role: str) -> Dict[str, Any]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        sub = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_SUBMISSIONS" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        if not sub:
            raise KeyError("Submission not found")
        if sub["status"] != "DRAFT":
            raise ValueError(f"Only DRAFT submissions can be submitted (current: {sub['status']})")
        refuse_closed_cycle(sub)

        lines = _fetch_all(
            conn,
            'SELECT * FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        for ln in lines:
            if ln["is_edited"] and not (ln["bp_reason"] or "").strip():
                raise ValueError(f"Currency {ln['currency']} was edited without a mandatory reason")
            # The invoice postings (open item exposure) follow the same rule as the cash value.
            if invoices_differ_from_ai(ln.get("ai_invoices_dc"), ln.get("bp_invoices_dc")) and not (
                ln.get("bp_invoices_reason") or ""
            ).strip():
                raise ValueError(
                    f"Expected invoice postings of {ln['currency']} were edited without a mandatory reason"
                )

        now_ts = _ts_param(conn)
        conn.execute(
            text(
                """
                UPDATE "ARCF_SUBMISSIONS"
                SET "STATUS" = 'SUBMITTED',
                    "SUBMITTED_AT" = :ts,
                    "UPDATED_AT" = :ts,
                    "OWNER_USER" = :owner
                WHERE "SUBMISSION_ID" = :sid
                """
            ),
            {"ts": now_ts, "owner": actor_user, "sid": submission_id},
        )
        edited_count = sum(1 for ln in lines if ln["is_edited"])
        _insert_notification(
            conn,
            origin_cycle=sub["origin_cycle"],
            company_code=sub["company_code"],
            submission_id=submission_id,
            target_role="hedge_manager",
            kind="SUBMISSION",
            title=f"{sub['company_code']} submitted {sub['origin_cycle']} forecast (v{sub['version_no']})",
            message=(
                f"Business Partner ({actor_user}) submitted version v{sub['version_no']} "
                f"with {edited_count} adjusted currency line(s) out of {len(lines)}."
            ),
            sender_user=actor_user,
            sender_role=actor_role,
        )
        write_audit_event(
            conn,
            origin_cycle=sub["origin_cycle"],
            company_code=sub["company_code"],
            actor_user=actor_user,
            actor_role=actor_role,
            action="SUBMISSION_SUBMITTED",
            entity_type="SUBMISSION",
            entity_id=submission_id,
            payload={
                "version_no": sub["version_no"],
                "edited_lines": edited_count,
                "total_lines": len(lines),
            },
        )
    return get_submission_by_id(submission_id)  # type: ignore[return-value]


def reject_submission(
    *,
    submission_id: str,
    comment: str,
    flagged_currencies: Sequence[str],
    actor_user: str,
    actor_role: str,
) -> Dict[str, Any]:
    """Hedge Manager returns a submitted forecast to the BP with mandatory reasoning."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        sub = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_SUBMISSIONS" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        if not sub:
            raise KeyError("Submission not found")
        if sub["status"] != "SUBMITTED":
            raise ValueError(f"Only SUBMITTED forecasts can be returned (current: {sub['status']})")

        now_ts = _ts_param(conn)
        flagged = [c.upper() for c in flagged_currencies]
        full_comment = comment.strip()
        if flagged:
            full_comment = f"[{', '.join(flagged)}] {full_comment}"

        conn.execute(
            text(
                """
                UPDATE "ARCF_SUBMISSIONS"
                SET "STATUS" = 'CHANGES_REQUESTED',
                    "REVIEWED_BY" = :reviewer,
                    "REVIEWED_AT" = :ts,
                    "REVIEW_COMMENT" = :comment,
                    "UPDATED_AT" = :ts
                WHERE "SUBMISSION_ID" = :sid
                """
            ),
            {
                "reviewer": actor_user,
                "ts": now_ts,
                "comment": full_comment,
                "sid": submission_id,
            },
        )
        _insert_notification(
            conn,
            origin_cycle=sub["origin_cycle"],
            company_code=sub["company_code"],
            submission_id=submission_id,
            target_role="business_partner",
            kind="REJECTION",
            title=f"Revision requested for {sub['company_code']} ({sub['origin_cycle']} v{sub['version_no']})",
            message=full_comment,
            sender_user=actor_user,
            sender_role=actor_role,
        )
        write_audit_event(
            conn,
            origin_cycle=sub["origin_cycle"],
            company_code=sub["company_code"],
            actor_user=actor_user,
            actor_role=actor_role,
            action="HM_SUBMISSION_REJECTED",
            entity_type="SUBMISSION",
            entity_id=submission_id,
            payload={
                "version_no": sub["version_no"],
                "flagged_currencies": flagged,
                "comment": full_comment,
            },
        )
    return get_submission_by_id(submission_id)  # type: ignore[return-value]


def start_revision(submission_id: str, actor_user: str, actor_role: str) -> Dict[str, Any]:
    """Create version v+1 in DRAFT from a CHANGES_REQUESTED submission, preserving v intact."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        prev = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_SUBMISSIONS" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        if not prev:
            raise KeyError("Submission not found")
        if prev["status"] != "CHANGES_REQUESTED":
            raise ValueError(
                f"Revision can only be started from CHANGES_REQUESTED (current: {prev['status']})"
            )
        refuse_closed_cycle(prev)

        prev_lines = _fetch_all(
            conn,
            'SELECT * FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        now_ts = _ts_param(conn)
        conn.execute(
            text(
                'UPDATE "ARCF_SUBMISSIONS" SET "IS_CURRENT" = :f WHERE "SUBMISSION_ID" = :sid'
            ),
            {"f": _bool_param(conn, False), "sid": submission_id},
        )

        new_sid = new_id()
        next_version = int(prev["version_no"]) + 1
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_SUBMISSIONS" (
                    "SUBMISSION_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "BG",
                    "RUN_ID", "VERSION_NO", "STATUS", "OWNER_USER",
                    "REVIEW_COMMENT", "IS_CURRENT", "UPDATED_AT"
                ) VALUES (
                    :sid, :cycle, :co, :bg, :run_id, :ver, 'DRAFT', :owner,
                    :review_comment, :is_cur, :ts
                )
                """
            ),
            {
                "sid": new_sid,
                "cycle": prev["origin_cycle"],
                "co": prev["company_code"],
                "bg": prev["bg"],
                "run_id": prev["run_id"],
                "ver": next_version,
                "owner": actor_user,
                "review_comment": prev["review_comment"],
                "is_cur": _bool_param(conn, True),
                "ts": now_ts,
            },
        )
        for ln in prev_lines:
            inv_fields = _revision_invoice_fields(ln)
            conn.execute(
                text(
                    """
                    INSERT INTO "ARCF_SUBMISSION_LINES" (
                        "SUB_LINE_ID", "SUBMISSION_ID", "CURRENCY", "HORIZON",
                        "TARGET_MONTH", "AI_BASELINE_DC", "BP_VALUE_DC",
                        "BP_DELTA_DC", "BP_DELTA_PCT", "IS_EDITED", "BP_REASON",
                        "EDIT_SOURCE", "EDITED_BY", "EDITED_AT",
                        "AI_INVOICES_DC", "BP_INVOICES_DC", "BP_INVOICES_REASON",
                        "INVOICES_EDIT_SOURCE", "INVOICES_EDITED_BY", "INVOICES_EDITED_AT"
                    ) VALUES (
                        :id, :sid, :ccy, :h, :tm, :ai, :bp, :delta, :dpct,
                        :edited, :reason, :src, :by, :at,
                        :ai_inv, :bp_inv, :inv_reason, :inv_src, :inv_by, :inv_at
                    )
                    """
                ),
                {
                    "id": new_id(),
                    "sid": new_sid,
                    "ccy": ln["currency"],
                    "h": ln["horizon"],
                    "tm": ln["target_month"],
                    "ai": ln["ai_baseline_dc"],
                    "bp": ln["bp_value_dc"],
                    "delta": ln["bp_delta_dc"],
                    "dpct": ln["bp_delta_pct"],
                    "edited": _bool_param(conn, bool(ln["is_edited"])),
                    "reason": ln["bp_reason"],
                    "src": ln["edit_source"],
                    "by": ln["edited_by"],
                    "at": _ts_param(conn) if ln["is_edited"] else None,
                    # The invoice postings carry over as the BP left them in version v (see
                    # _revision_invoice_fields for lines that never had a BP value).
                    **inv_fields,
                    # Fresh timestamp like the cash value: the read value is an ISO string with "Z".
                    "inv_at": _ts_param(conn) if ln.get("invoices_edited_at") else None,
                },
            )

        write_audit_event(
            conn,
            origin_cycle=prev["origin_cycle"],
            company_code=prev["company_code"],
            actor_user=actor_user,
            actor_role=actor_role,
            action="BP_REVISION_STARTED",
            entity_type="SUBMISSION",
            entity_id=new_sid,
            payload={
                "previous_submission_id": submission_id,
                "previous_version": prev["version_no"],
                "new_version": next_version,
            },
        )
    return get_submission_by_id(new_sid)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Approvals & Immutable Handoff (APPROVED -> EXPORTED -> ACKNOWLEDGED)
# ---------------------------------------------------------------------------

def get_approval_for_cycle(origin_cycle: str, company_code: Optional[str] = None) -> Optional[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = 'SELECT * FROM "ARCF_APPROVALS" WHERE "ORIGIN_CYCLE" = :cycle'
        params: Dict[str, Any] = {"cycle": origin_cycle}
        if company_code and company_code != "*":
            sql += ' AND "COMPANY_CODE" = :co'
            params["co"] = company_code
        sql += ' ORDER BY "APPROVED_AT" DESC'
        ap = _fetch_one(conn, sql, params)
        if ap and ap.get("snapshot_json"):
            ap["snapshot"] = json.loads(ap["snapshot_json"])
        return ap


def get_approval_by_id(approval_id: str) -> Optional[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        ap = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_APPROVALS" WHERE "APPROVAL_ID" = :aid',
            {"aid": approval_id},
        )
        if ap and ap.get("snapshot_json"):
            ap["snapshot"] = json.loads(ap["snapshot_json"])
        return ap


def approve_submission(
    *,
    submission_id: str,
    actor_user: str,
    actor_role: str,
) -> Dict[str, Any]:
    """Approve a SUBMITTED forecast and create an immutable Treasury snapshot."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        sub = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_SUBMISSIONS" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        if not sub:
            raise KeyError("Submission not found")
        if sub["status"] != "SUBMITTED":
            raise ValueError(f"Only SUBMITTED forecasts can be approved (current: {sub['status']})")

        sub_lines = _fetch_all(
            conn,
            'SELECT * FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid',
            {"sid": submission_id},
        )
        fc_lines = _fetch_all(
            conn,
            'SELECT * FROM "ARCF_FORECAST_LINES" WHERE "RUN_ID" = :rid AND "HORIZON" = 1',
            {"rid": sub["run_id"]},
        )
        fc_map = {f["currency"]: f for f in fc_lines}

        snapshot_rows = []
        for sl in sorted(sub_lines, key=lambda r: currency_sort_key(r["currency"])):
            fl = fc_map.get(sl["currency"], {})
            fx = float(fl.get("fx_rate_to_eur") or 1.0)
            snapshot_rows.append(
                {
                    "company_code": sub["company_code"],
                    "bg": sub["bg"],
                    "currency": sl["currency"],
                    "is_hedged_fx": bool(fl.get("is_hedged_fx", sl["currency"] != "EUR")),
                    "target_month": sl["target_month"],
                    "ai_open_invoices_dc": float(fl.get("ai_open_invoices") or 0.0),
                    "ai_open_orders_dc": float(fl.get("ai_open_orders") or 0.0),
                    "ai_sales_plan_dc": float(fl.get("ai_sales_plan") or 0.0),
                    "ai_unlinked_cash_dc": float(fl.get("ai_unlinked_cash") or 0.0),
                    "ai_baseline_dc": float(sl["ai_baseline_dc"]),
                    "approved_amount_dc": float(sl["bp_value_dc"]),
                    "bp_delta_dc": float(sl["bp_delta_dc"]),
                    "bp_delta_pct": float(sl["bp_delta_pct"]),
                    "fx_rate_to_eur": fx,
                    "approved_amount_eur": round(float(sl["bp_value_dc"]) * fx, 2),
                    "ai_baseline_eur": round(float(sl["ai_baseline_dc"]) * fx, 2),
                    "is_edited": bool(sl["is_edited"]),
                    "bp_reason": sl["bp_reason"] or "",
                    # Open item exposure: approved expected invoice postings next to the AI value.
                    "ai_invoices_dc": sl.get("ai_invoices_dc"),
                    "bp_invoices_dc": sl.get("bp_invoices_dc"),
                    "bp_invoices_eur": (
                        round(float(sl["bp_invoices_dc"]) * fx, 2)
                        if sl.get("bp_invoices_dc") is not None
                        else None
                    ),
                    "invoices_is_edited": invoices_differ_from_ai(
                        sl.get("ai_invoices_dc"), sl.get("bp_invoices_dc")
                    ),
                    "bp_invoices_reason": sl.get("bp_invoices_reason") or "",
                }
            )

        now_ts = _ts_param(conn)
        approval_id = new_id()
        snapshot_payload = {
            "approval_id": approval_id,
            "submission_id": submission_id,
            "run_id": sub["run_id"],
            "origin_cycle": sub["origin_cycle"],
            "company_code": sub["company_code"],
            "version_no": sub["version_no"],
            "rows": snapshot_rows,
        }

        conn.execute(
            text(
                """
                INSERT INTO "ARCF_APPROVALS" (
                    "APPROVAL_ID", "SUBMISSION_ID", "ORIGIN_CYCLE", "COMPANY_CODE",
                    "STATUS", "APPROVED_BY", "APPROVED_AT", "SNAPSHOT_JSON"
                ) VALUES (
                    :aid, :sid, :cycle, :co, 'APPROVED', :by, :ts, :snap
                )
                """
            ),
            {
                "aid": approval_id,
                "sid": submission_id,
                "cycle": sub["origin_cycle"],
                "co": sub["company_code"],
                "by": actor_user,
                "ts": now_ts,
                "snap": json.dumps(snapshot_payload),
            },
        )
        conn.execute(
            text(
                """
                UPDATE "ARCF_SUBMISSIONS"
                SET "STATUS" = 'APPROVED',
                    "REVIEWED_BY" = :by,
                    "REVIEWED_AT" = :ts,
                    "UPDATED_AT" = :ts
                WHERE "SUBMISSION_ID" = :sid
                """
            ),
            {"by": actor_user, "ts": now_ts, "sid": submission_id},
        )
        _insert_notification(
            conn,
            origin_cycle=sub["origin_cycle"],
            company_code=sub["company_code"],
            submission_id=submission_id,
            target_role="business_partner",
            kind="APPROVAL",
            title=f"Forecast approved for {sub['company_code']} ({sub['origin_cycle']} v{sub['version_no']})",
            message=f"Hedge Manager ({actor_user}) approved version v{sub['version_no']} for Treasury hand-off.",
            sender_user=actor_user,
            sender_role=actor_role,
        )
        write_audit_event(
            conn,
            origin_cycle=sub["origin_cycle"],
            company_code=sub["company_code"],
            actor_user=actor_user,
            actor_role=actor_role,
            action="HM_FORECAST_APPROVED",
            entity_type="APPROVAL",
            entity_id=approval_id,
            payload={
                "submission_id": submission_id,
                "version_no": sub["version_no"],
                "hedged_fx_total_eur": round(
                    sum(r["approved_amount_eur"] for r in snapshot_rows if r["is_hedged_fx"]), 2
                ),
            },
        )
    return get_approval_by_id(approval_id)  # type: ignore[return-value]


def mark_approval_exported(
    approval_id: str, export_format: str, actor_user: str, actor_role: str
) -> Dict[str, Any]:
    """Transition APPROVED -> EXPORTED (idempotent if already EXPORTED/ACKNOWLEDGED)."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        ap = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_APPROVALS" WHERE "APPROVAL_ID" = :aid',
            {"aid": approval_id},
        )
        if not ap:
            raise KeyError("Approval not found")
        now_ts = _ts_param(conn)
        if ap["status"] == "APPROVED":
            conn.execute(
                text(
                    """
                    UPDATE "ARCF_APPROVALS"
                    SET "STATUS" = 'EXPORTED',
                        "EXPORTED_AT" = :ts,
                        "EXPORT_FORMAT" = :fmt
                    WHERE "APPROVAL_ID" = :aid
                    """
                ),
                {"ts": now_ts, "fmt": export_format.upper(), "aid": approval_id},
            )
            conn.execute(
                text(
                    'UPDATE "ARCF_SUBMISSIONS" SET "STATUS" = \'EXPORTED\', "UPDATED_AT" = :ts WHERE "SUBMISSION_ID" = :sid'
                ),
                {"ts": now_ts, "sid": ap["submission_id"]},
            )
        write_audit_event(
            conn,
            origin_cycle=ap["origin_cycle"],
            company_code=ap["company_code"],
            actor_user=actor_user,
            actor_role=actor_role,
            action="TREASURY_PACKAGE_EXPORTED",
            entity_type="APPROVAL",
            entity_id=approval_id,
            payload={"format": export_format.upper(), "previous_status": ap["status"]},
        )
    return get_approval_by_id(approval_id)  # type: ignore[return-value]


def mark_approval_acknowledged(
    approval_id: str, actor_user: str, actor_role: str
) -> Dict[str, Any]:
    """Immutable transition EXPORTED -> ACKNOWLEDGED."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        ap = _fetch_one(
            conn,
            'SELECT * FROM "ARCF_APPROVALS" WHERE "APPROVAL_ID" = :aid',
            {"aid": approval_id},
        )
        if not ap:
            raise KeyError("Approval not found")
        if ap["status"] != "EXPORTED":
            raise ValueError(
                f"Only EXPORTED approvals can be acknowledged (current: {ap['status']})"
            )
        now_ts = _ts_param(conn)
        conn.execute(
            text(
                """
                UPDATE "ARCF_APPROVALS"
                SET "STATUS" = 'ACKNOWLEDGED',
                    "ACKNOWLEDGED_AT" = :ts,
                    "ACKNOWLEDGED_BY" = :by
                WHERE "APPROVAL_ID" = :aid
                """
            ),
            {"ts": now_ts, "by": actor_user, "aid": approval_id},
        )
        conn.execute(
            text(
                'UPDATE "ARCF_SUBMISSIONS" SET "STATUS" = \'ACKNOWLEDGED\', "UPDATED_AT" = :ts WHERE "SUBMISSION_ID" = :sid'
            ),
            {"ts": now_ts, "sid": ap["submission_id"]},
        )
        write_audit_event(
            conn,
            origin_cycle=ap["origin_cycle"],
            company_code=ap["company_code"],
            actor_user=actor_user,
            actor_role=actor_role,
            action="TREASURY_ACKNOWLEDGED",
            entity_type="APPROVAL",
            entity_id=approval_id,
            payload={"acknowledged_by": actor_user},
        )
    return get_approval_by_id(approval_id)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------

def _insert_notification(
    conn,
    *,
    origin_cycle: str,
    company_code: str,
    submission_id: Optional[str],
    target_role: str,
    kind: str,
    title: str,
    message: str,
    sender_user: str,
    sender_role: str,
) -> str:
    nid = new_id()
    conn.execute(
        text(
            """
            INSERT INTO "ARCF_NOTIFICATIONS" (
                "NOTIFICATION_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "SUBMISSION_ID",
                "TARGET_ROLE", "KIND", "TITLE", "MESSAGE",
                "SENDER_USER", "SENDER_ROLE", "IS_READ", "CREATED_AT"
            ) VALUES (
                :nid, :cycle, :co, :sid, :trole, :kind, :title, :msg,
                :suser, :srole, :is_read, :ts
            )
            """
        ),
        {
            "nid": nid,
            "cycle": origin_cycle,
            "co": company_code,
            "sid": submission_id,
            "trole": target_role,
            "kind": kind,
            "title": title,
            "msg": message,
            "suser": sender_user,
            "srole": sender_role,
            "is_read": _bool_param(conn, False),
            "ts": _ts_param(conn),
        },
    )
    return nid


def create_nudge(
    *,
    origin_cycle: str,
    company_code: str,
    message: str,
    actor_user: str,
    actor_role: str,
    submission_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Store a Hedge Manager reminder for the Business Partners of one company code.

    The notification targets the ``business_partner`` role and the company
    code; every BP whose roles include that company code sees it.

    Raises:
        KeyError: No forecast run exists for this cycle and company code, so a
            reminder would reach nobody (typo or unknown company code).
    """
    if get_latest_run(origin_cycle, company_code) is None:
        raise KeyError(f"No forecast for company code '{company_code}' in cycle '{origin_cycle}'")
    ensure_hana_ready()
    engine = get_engine()
    with engine.begin() as conn:
        nid = _insert_notification(
            conn,
            origin_cycle=origin_cycle,
            company_code=company_code,
            submission_id=submission_id,
            target_role="business_partner",
            kind="NUDGE",
            title=f"Completion reminder — {company_code} ({origin_cycle})",
            message=message.strip(),
            sender_user=actor_user,
            sender_role=actor_role,
        )
        write_audit_event(
            conn,
            origin_cycle=origin_cycle,
            company_code=company_code,
            actor_user=actor_user,
            actor_role=actor_role,
            action="HM_NUDGE_SENT",
            entity_type="NOTIFICATION",
            entity_id=nid,
            payload={"message": message.strip(), "submission_id": submission_id},
        )
        return _fetch_one(
            conn,
            'SELECT * FROM "ARCF_NOTIFICATIONS" WHERE "NOTIFICATION_ID" = :nid',
            {"nid": nid},
        )  # type: ignore[return-value]


def _notification_scope_sql(
    target_role: str, company_codes: Optional[Sequence[str]]
) -> Tuple[str, Dict[str, Any]]:
    """Build the WHERE clause that limits notifications to a role and company codes.

    Args:
        target_role: Active role of the caller (``business_partner`` ...).
        company_codes: Allowed company codes, or ``None`` for all of them.

    Returns:
        ``(sql, params)`` to append after ``WHERE`` (table alias ``n``).
    """
    sql = 'n."TARGET_ROLE" = :trole'
    params: Dict[str, Any] = {"trole": target_role}
    if company_codes is not None:
        if not company_codes:
            return sql + " AND 1 = 0", params
        names = []
        for i, code in enumerate(company_codes):
            params[f"co{i}"] = code
            names.append(f":co{i}")
        sql += f' AND n."COMPANY_CODE" IN ({", ".join(names)})'
    return sql, params


def _apply_user_read_state(row: Dict[str, Any]) -> Dict[str, Any]:
    """Replace the shared read columns with the caller's own read state."""
    row["is_read"] = row.pop("user_read_id", None) is not None
    row["read_at"] = row.pop("user_read_at", None)
    row["reply_text"] = row.pop("user_reply_text", None)
    return row


def list_notifications(
    target_role: str,
    user_id: str,
    company_codes: Optional[Sequence[str]] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """List the notifications a user should see, with that user's read state.

    Args:
        target_role: Active role of the caller; notifications are addressed to roles.
        user_id: Stable user identifier (XSUAA logon name) used for read status.
        company_codes: Business Partner scope; ``None`` = every company code.
        limit: Maximum number of rows (newest first).

    Returns:
        Notification dicts. ``is_read``, ``read_at`` and ``reply_text`` are
        those of ``user_id`` (from ARCF_NOTIFICATION_READS), not shared.
    """
    ensure_hana_ready()
    engine = get_engine()
    where_sql, params = _notification_scope_sql(target_role, company_codes)
    params["uid"] = user_id
    with engine.connect() as conn:
        rows = _fetch_all(
            conn,
            f"""
            SELECT n.*,
                   r."READ_ID" AS "USER_READ_ID",
                   r."READ_AT" AS "USER_READ_AT",
                   r."REPLY_TEXT" AS "USER_REPLY_TEXT"
            FROM "ARCF_NOTIFICATIONS" n
            LEFT JOIN "ARCF_NOTIFICATION_READS" r
                   ON r."NOTIFICATION_ID" = n."NOTIFICATION_ID" AND r."USER_ID" = :uid
            WHERE {where_sql}
            ORDER BY n."CREATED_AT" DESC
            """,
            params,
        )
        return [_apply_user_read_state(r) for r in rows[:limit]]


def _get_notification_for_user(
    conn,
    notification_id: str,
    target_role: str,
    user_id: str,
    company_codes: Optional[Sequence[str]],
) -> Optional[Dict[str, Any]]:
    """Fetch one notification only if the caller may see it, with their read state."""
    where_sql, params = _notification_scope_sql(target_role, company_codes)
    params.update({"uid": user_id, "nid": notification_id})
    row = _fetch_one(
        conn,
        f"""
        SELECT n.*,
               r."READ_ID" AS "USER_READ_ID",
               r."READ_AT" AS "USER_READ_AT",
               r."REPLY_TEXT" AS "USER_REPLY_TEXT"
        FROM "ARCF_NOTIFICATIONS" n
        LEFT JOIN "ARCF_NOTIFICATION_READS" r
               ON r."NOTIFICATION_ID" = n."NOTIFICATION_ID" AND r."USER_ID" = :uid
        WHERE n."NOTIFICATION_ID" = :nid AND {where_sql}
        """,
        params,
    )
    return _apply_user_read_state(row) if row else None


def mark_notification_read(
    notification_id: str,
    *,
    user_id: str,
    actor_user: str,
    actor_role: str,
    company_codes: Optional[Sequence[str]] = None,
    reply_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Mark a notification as read for one user and optionally reply to the sender role.

    Args:
        notification_id: Notification to mark.
        user_id: Stable identifier of the reader (one read row per user).
        actor_user: Display name stored with the read row and the audit event.
        actor_role: Active role of the reader; must match the notification target.
        company_codes: Reader's company-code scope (``None`` = all).
        reply_text: Optional reply. Each reply creates a new ``REPLY``
            notification for the Hedge Managers, so several readers can reply.

    Returns:
        The notification with the reader's own read state.

    Raises:
        KeyError: Not found, or not visible to this user (role / company code),
            so the caller cannot probe other company codes.
    """
    ensure_hana_ready()
    engine = get_engine()
    reply = reply_text.strip() if reply_text and reply_text.strip() else None
    with engine.begin() as conn:
        notif = _get_notification_for_user(conn, notification_id, actor_role, user_id, company_codes)
        if not notif:
            raise KeyError("Notification not found")

        now_ts = _ts_param(conn)
        existing = _fetch_one(
            conn,
            """
            SELECT "READ_ID" FROM "ARCF_NOTIFICATION_READS"
            WHERE "NOTIFICATION_ID" = :nid AND "USER_ID" = :uid
            """,
            {"nid": notification_id, "uid": user_id},
        )
        if existing:
            # Keep the first READ_AT; only store a new reply.
            if reply:
                conn.execute(
                    text('UPDATE "ARCF_NOTIFICATION_READS" SET "REPLY_TEXT" = :reply WHERE "READ_ID" = :rid'),
                    {"reply": reply, "rid": existing["read_id"]},
                )
        else:
            conn.execute(
                text(
                    """
                    INSERT INTO "ARCF_NOTIFICATION_READS" (
                        "READ_ID", "NOTIFICATION_ID", "USER_ID", "USER_NAME", "READ_AT", "REPLY_TEXT"
                    ) VALUES (:rid, :nid, :uid, :uname, :ts, :reply)
                    """
                ),
                {
                    "rid": new_id(),
                    "nid": notification_id,
                    "uid": user_id,
                    "uname": actor_user,
                    "ts": now_ts,
                    "reply": reply,
                },
            )

        if reply:
            _insert_notification(
                conn,
                origin_cycle=notif["origin_cycle"],
                company_code=notif["company_code"],
                submission_id=notif["submission_id"],
                target_role="hedge_manager",
                kind="REPLY",
                title=f"BP reply — {notif['company_code']} ({notif['origin_cycle']})",
                message=reply,
                sender_user=actor_user,
                sender_role=actor_role,
            )
            write_audit_event(
                conn,
                origin_cycle=notif["origin_cycle"],
                company_code=notif["company_code"],
                actor_user=actor_user,
                actor_role=actor_role,
                action="BP_NOTIFICATION_REPLIED",
                entity_type="NOTIFICATION",
                entity_id=notification_id,
                payload={"reply": reply, "user_id": user_id},
            )
        return _get_notification_for_user(conn, notification_id, actor_role, user_id, company_codes)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Audit Log & Recalculation Jobs
# ---------------------------------------------------------------------------

def list_audit_log(
    *,
    origin_cycle: Optional[str] = None,
    actor_role: Optional[str] = None,
    action: Optional[str] = None,
    limit: int = 300,
) -> List[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        sql = 'SELECT * FROM "ARCF_AUDIT_LOG" WHERE 1=1'
        params: Dict[str, Any] = {}
        if origin_cycle:
            sql += ' AND "ORIGIN_CYCLE" = :cycle'
            params["cycle"] = origin_cycle
        if actor_role:
            sql += ' AND "ACTOR_ROLE" = :role'
            params["role"] = actor_role
        if action:
            sql += ' AND "ACTION" = :action'
            params["action"] = action
        sql += ' ORDER BY "CREATED_AT" DESC'
        rows = _fetch_all(conn, sql, params)
    for r in rows[:limit]:
        try:
            r["payload"] = json.loads(r.get("payload_json") or "{}")
        except json.JSONDecodeError:
            r["payload"] = {}
    return rows[:limit]


def create_recalc_job(
    *,
    origin_cycle: str,
    company_code: str,
    mode: str,
    variant: str,
    band_method: str,
    with_unlinked: bool,
    triggered_by: str,
) -> Dict[str, Any]:
    ensure_hana_ready()
    engine = get_engine()
    job_id = new_id()
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_RECALC_JOBS" (
                    "JOB_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "MODE",
                    "VARIANT", "BAND_METHOD", "WITH_UNLINKED", "STATUS",
                    "CURRENT_STEP", "PROGRESS_PCT", "TRIGGERED_BY", "STARTED_AT"
                ) VALUES (
                    :jid, :cycle, :co, :mode, :var, :bm, :wu, 'QUEUED',
                    'Queued', 0, :by, :ts
                )
                """
            ),
            {
                "jid": job_id,
                "cycle": origin_cycle,
                "co": company_code,
                "mode": mode,
                "var": variant,
                "bm": band_method,
                "wu": _bool_param(conn, with_unlinked),
                "by": triggered_by,
                "ts": _ts_param(conn),
            },
        )
        return _fetch_one(
            conn, 'SELECT * FROM "ARCF_RECALC_JOBS" WHERE "JOB_ID" = :jid', {"jid": job_id}
        )  # type: ignore[return-value]


def update_recalc_job(
    job_id: str,
    *,
    status: str,
    current_step: str,
    progress_pct: int,
    result_run_id: Optional[str] = None,
    error_message: Optional[str] = None,
) -> None:
    ensure_hana_ready()
    engine = get_engine()
    finished = status in ("COMPLETED", "FAILED")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE "ARCF_RECALC_JOBS"
                SET "STATUS" = :st,
                    "CURRENT_STEP" = :step,
                    "PROGRESS_PCT" = :pct,
                    "RESULT_RUN_ID" = COALESCE(:rid, "RESULT_RUN_ID"),
                    "ERROR_MESSAGE" = COALESCE(:err, "ERROR_MESSAGE"),
                    "FINISHED_AT" = CASE WHEN :fin = 1 THEN :ts ELSE "FINISHED_AT" END
                WHERE "JOB_ID" = :jid
                """
            ),
            {
                "st": status,
                "step": current_step,
                "pct": progress_pct,
                "rid": result_run_id,
                "err": error_message,
                "fin": 1 if finished else 0,
                "ts": _ts_param(conn),
                "jid": job_id,
            },
        )


def get_recalc_job(job_id: str) -> Optional[Dict[str, Any]]:
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        return _fetch_one(
            conn, 'SELECT * FROM "ARCF_RECALC_JOBS" WHERE "JOB_ID" = :jid', {"jid": job_id}
        )


def save_new_forecast_run(
    *,
    run_meta: Dict[str, Any],
    lines: List[Dict[str, Any]],
    actor_user: str,
    actor_role: str,
    sync_open_draft: bool = True,
    org_detail: Optional[List[Dict[str, Any]]] = None,
    drilldown_items: Optional[List[Dict[str, Any]]] = None,
    segments: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Persist an immutable new forecast run and mark previous runs for that cycle as superseded.

    Args:
        run_meta: Run attributes (cycle, company code, variant, cut-off, ...).
        lines: Forecast lines per currency and horizon.
        actor_user: Display name of the user or job.
        actor_role: Role of the actor.
        sync_open_draft: Refresh the open draft submission with the new AI values.
        org_detail: Sales plan per organisation and month.
        drilldown_items: Largest open accounts per currency.
        segments: Ranges of the totals over several currencies.

    Returns:
        Id of the new run. Everything is written in one transaction.
    """
    ensure_hana_ready()
    engine = get_engine()
    run_id = run_meta.get("run_id") or new_id()
    origin_cycle = run_meta["origin_cycle"]
    company_code = run_meta["company_code"]

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE "ARCF_FORECAST_RUNS"
                SET "IS_LATEST" = :f, "STATUS" = 'SUPERSEDED'
                WHERE "ORIGIN_CYCLE" = :cycle AND "COMPANY_CODE" = :co AND "IS_LATEST" = :t
                """
            ),
            {
                "f": _bool_param(conn, False),
                "t": _bool_param(conn, True),
                "cycle": origin_cycle,
                "co": company_code,
            },
        )
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_FORECAST_RUNS" (
                    "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "BG", "VARIANT",
                    "BAND_METHOD", "WITH_UNLINKED", "CUTOFF_DATE", "DOWNLOAD_DATE",
                    "PLAN_ROLE", "PLAN_SNAPSHOT_DATE", "RUN_TYPE", "STATUS",
                    "IS_LATEST", "TRIGGERED_BY", "CREATED_AT", "DATA_WARNINGS", "LOAD_ID"
                ) VALUES (
                    :run_id, :cycle, :co, :bg, :variant, :bm, :wu,
                    :cutoff, :download, :prole, :psnap, :rtype, 'ACTIVE',
                    :is_latest, :by, :ts, :warnings, :load_id
                )
                """
            ),
            {
                "run_id": run_id,
                "cycle": origin_cycle,
                "co": company_code,
                "bg": run_meta["bg"],
                "variant": run_meta["variant"],
                "bm": run_meta["band_method"],
                "wu": _bool_param(conn, bool(run_meta["with_unlinked"])),
                "cutoff": run_meta["cutoff_date"],
                "download": run_meta["download_date"],
                "prole": run_meta.get("plan_role", "HEADLINE"),
                "psnap": run_meta.get("plan_snapshot_date"),
                "rtype": run_meta.get("run_type", "RECALIBRATE"),
                "is_latest": _bool_param(conn, True),
                "by": actor_user,
                "ts": _ts_param(conn),
                "warnings": "\n".join(run_meta.get("data_warnings") or []) or None,
                "load_id": run_meta.get("load_id"),
            },
        )

        for ln in lines:
            conn.execute(
                text(
                    """
                    INSERT INTO "ARCF_FORECAST_LINES" (
                        "LINE_ID", "RUN_ID", "ORIGIN_CYCLE", "TARGET_MONTH", "HORIZON",
                        "COMPANY_CODE", "BG", "CURRENCY", "IS_HEDGED_FX",
                        "AI_OPEN_INVOICES", "AI_OPEN_ORDERS", "AI_SALES_PLAN", "AI_UNLINKED_CASH",
                        "AI_TOTAL_DC", "AI_TOTAL_EUR", "FX_RATE_TO_EUR",
                        "P10_DC", "P33_DC", "P50_DC", "P90_DC", "HALF_WIDTH_80_DC",
                        "CONFIDENCE_TIER", "CONFIDENCE_REASON",
                        "SHARE_VAR_A", "SHARE_VAR_F_RATE", "SHARE_VAR_F_VOL_B",
                        "SHARE_VAR_F_VOL_C", "SHARE_VAR_U",
                        "AI_INVOICES_DC",
                        "BAND_K_SOURCE", "BAND_K_FACTOR", "BAND_N_PAST_EXACT", "BAND_N_PAST_DONOR",
                        "IND_SD_DC", "BAND_N_PAST_OBS",
                        "INV_IND_SD_DC", "INV_P10_DC", "INV_P33_DC", "INV_P90_DC", "INV_HALF_WIDTH_80_DC",
                        "INV_CONFIDENCE_TIER", "INV_CONFIDENCE_REASON", "INV_BAND_K_SOURCE", "INV_BAND_K_FACTOR",
                        "INV_BAND_N_PAST_OBS", "INV_SHARE_VAR_B", "INV_SHARE_VAR_PLAN", "INV_SHARE_VAR_C0"
                    ) VALUES (
                        :lid, :rid, :cycle, :tm, :h, :co, :bg, :ccy, :fx_flag,
                        :a, :b, :c, :u, :tot_dc, :tot_eur, :fx,
                        :p10, :p33, :p50, :p90, :hw, :ctier, :creason,
                        :sva, :svfr, :svvb, :svvc, :svu,
                        :ai_inv,
                        :k_src, :k_fac, :n_ex, :n_don, :ind_sd, :n_obs,
                        :inv_sd, :inv_p10, :inv_p33, :inv_p90, :inv_hw,
                        :inv_tier, :inv_reason, :inv_k_src, :inv_k_fac,
                        :inv_n_obs, :inv_svb, :inv_svp, :inv_svc0
                    )
                    """
                ),
                {
                    "lid": new_id(),
                    "rid": run_id,
                    "cycle": origin_cycle,
                    "tm": ln["target_month"],
                    "h": int(ln["horizon"]),
                    "co": company_code,
                    "bg": ln.get("bg", run_meta["bg"]),
                    "ccy": ln["currency"],
                    "fx_flag": _bool_param(conn, bool(ln.get("is_hedged_fx", ln["currency"] != "EUR"))),
                    "a": round(float(ln["ai_open_invoices"]), 2),
                    "b": round(float(ln["ai_open_orders"]), 2),
                    "c": round(float(ln["ai_sales_plan"]), 2),
                    "u": round(float(ln["ai_unlinked_cash"]), 2),
                    "tot_dc": round(float(ln["ai_total_dc"]), 2),
                    "tot_eur": round(float(ln["ai_total_eur"]), 2),
                    "fx": float(ln["fx_rate_to_eur"]),
                    "p10": ln.get("p10_dc"),
                    "p33": ln.get("p33_dc"),
                    "p50": ln.get("p50_dc"),
                    "p90": ln.get("p90_dc"),
                    "hw": ln.get("half_width_80_dc"),
                    "ctier": ln["confidence_tier"],
                    "creason": ln["confidence_reason"],
                    "sva": ln.get("share_var_a"),
                    "svfr": ln.get("share_var_f_rate"),
                    "svvb": ln.get("share_var_f_vol_b"),
                    "svvc": ln.get("share_var_f_vol_c"),
                    "svu": ln.get("share_var_u"),
                    "ai_inv": ln.get("ai_invoices_dc"),
                    "k_src": ln.get("band_k_source"),
                    "k_fac": ln.get("band_k_factor"),
                    "n_ex": ln.get("band_n_past_exact"),
                    "n_don": ln.get("band_n_past_donor"),
                    "ind_sd": ln.get("ind_sd_dc"),
                    "n_obs": ln.get("band_n_past_obs"),
                    # Invoice postings range; all empty when the line has no invoice forecast.
                    "inv_sd": ln.get("inv_ind_sd_dc"),
                    "inv_p10": ln.get("inv_p10_dc"),
                    "inv_p33": ln.get("inv_p33_dc"),
                    "inv_p90": ln.get("inv_p90_dc"),
                    "inv_hw": ln.get("inv_half_width_80_dc"),
                    "inv_tier": ln.get("inv_confidence_tier"),
                    "inv_reason": ln.get("inv_confidence_reason"),
                    "inv_k_src": ln.get("inv_band_k_source"),
                    "inv_k_fac": ln.get("inv_band_k_factor"),
                    "inv_n_obs": ln.get("inv_band_n_past_obs"),
                    "inv_svb": ln.get("inv_share_var_b"),
                    "inv_svp": ln.get("inv_share_var_plan"),
                    "inv_svc0": ln.get("inv_share_var_c0"),
                },
            )

        for sg in segments or []:
            conn.execute(
                text(
                    """
                    INSERT INTO "ARCF_FORECAST_SEGMENT_BANDS" (
                        "BAND_ID", "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "TARGET_MONTH", "HORIZON", "SEGMENT",
                        "FORECAST_EUR", "IND_SD_EUR", "P10_EUR", "P33_EUR", "P50_EUR", "P90_EUR", "HALF_WIDTH_80_EUR",
                        "K_SOURCE", "K_FACTOR", "N_PAST_EXACT", "N_PAST_OBS", "SHARE_VAR_U"
                    ) VALUES (
                        :bid, :rid, :cycle, :co, :tm, :h, :seg, :fc, :sd, :p10, :p33, :p50, :p90, :hw,
                        :k_src, :k_fac, :n_ex, :n_obs, :svu
                    )
                    """
                ),
                {
                    "bid": new_id(),
                    "rid": run_id,
                    "cycle": origin_cycle,
                    "co": company_code,
                    "tm": sg["target_month"],
                    "h": int(sg["horizon"]),
                    "seg": sg["segment"],
                    "fc": round(float(sg["forecast_eur"]), 2),
                    "sd": round(float(sg["ind_sd_eur"]), 2),
                    "p10": round(float(sg["p10_eur"]), 2),
                    "p33": round(float(sg["p33_eur"]), 2),
                    "p50": round(float(sg["p50_eur"]), 2),
                    "p90": round(float(sg["p90_eur"]), 2),
                    "hw": round(float(sg["half_width_80_eur"]), 2),
                    "k_src": sg.get("k_source"),
                    "k_fac": sg.get("k_factor"),
                    "n_ex": sg.get("n_past_exact"),
                    "n_obs": sg.get("n_past_obs"),
                    "svu": sg.get("share_var_u"),
                },
            )

        if sync_open_draft:
            is_closed = origin_cycle in closed_cycles(company_code)
            cur_sub = _fetch_one(
                conn,
                """
                SELECT * FROM "ARCF_SUBMISSIONS"
                WHERE "ORIGIN_CYCLE" = :cycle AND "COMPANY_CODE" = :co AND "IS_CURRENT" = :t
                """,
                {"cycle": origin_cycle, "co": company_code, "t": _bool_param(conn, True)},
            )
            h1_by_ccy = {ln["currency"]: ln for ln in lines if int(ln["horizon"]) == 1}
            # The draft of a closed cycle stays as it was: there is nothing left to submit.
            if cur_sub and cur_sub["status"] == "DRAFT" and not is_closed:
                conn.execute(
                    text(
                        'UPDATE "ARCF_SUBMISSIONS" SET "RUN_ID" = :rid, "UPDATED_AT" = :ts WHERE "SUBMISSION_ID" = :sid'
                    ),
                    {"rid": run_id, "ts": _ts_param(conn), "sid": cur_sub["submission_id"]},
                )
                sub_lines = _fetch_all(
                    conn,
                    'SELECT * FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid',
                    {"sid": cur_sub["submission_id"]},
                )
                for sl in sub_lines:
                    fl = h1_by_ccy.get(sl["currency"])
                    if not fl:
                        continue
                    new_ai = round(float(fl["ai_total_dc"]), 2)
                    bp_val = float(sl["bp_value_dc"]) if sl["is_edited"] else new_ai
                    delta = round(bp_val - new_ai, 2)
                    delta_pct = round((delta / new_ai) * 100.0, 2) if abs(new_ai) > 1e-6 else 0.0
                    # The invoice postings follow the same rule: a BP edit is kept, an AI-prefilled value moves
                    # to the new AI invoice forecast.
                    new_ai_inv = _round_opt(fl.get("ai_invoices_dc"))
                    inv_edited = invoices_differ_from_ai(sl.get("ai_invoices_dc"), sl.get("bp_invoices_dc"))
                    bp_inv = sl.get("bp_invoices_dc") if inv_edited else new_ai_inv
                    conn.execute(
                        text(
                            """
                            UPDATE "ARCF_SUBMISSION_LINES"
                            SET "AI_BASELINE_DC" = :ai,
                                "BP_VALUE_DC" = :bp,
                                "BP_DELTA_DC" = :delta,
                                "BP_DELTA_PCT" = :dpct,
                                "AI_INVOICES_DC" = :ai_inv,
                                "BP_INVOICES_DC" = :bp_inv
                            WHERE "SUB_LINE_ID" = :id
                            """
                        ),
                        {
                            "ai": new_ai,
                            "bp": bp_val,
                            "delta": delta,
                            "dpct": delta_pct,
                            "ai_inv": new_ai_inv,
                            "bp_inv": bp_inv,
                            "id": sl["sub_line_id"],
                        },
                    )
            elif not cur_sub:
                new_sid = new_id()
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_SUBMISSIONS" (
                            "SUBMISSION_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "BG",
                            "RUN_ID", "VERSION_NO", "STATUS", "OWNER_USER",
                            "IS_CURRENT", "UPDATED_AT"
                        ) VALUES (
                            :sid, :cycle, :co, :bg, :rid, 1, 'DRAFT', 'unassigned-bp',
                            :t, :ts
                        )
                        """
                    ),
                    {
                        "sid": new_sid,
                        "cycle": origin_cycle,
                        "co": company_code,
                        "bg": run_meta["bg"],
                        "rid": run_id,
                        "t": _bool_param(conn, True),
                        "ts": _ts_param(conn),
                    },
                )
                for ccy, fl in h1_by_ccy.items():
                    ai_val = round(float(fl["ai_total_dc"]), 2)
                    ai_inv = _round_opt(fl.get("ai_invoices_dc"))
                    conn.execute(
                        text(
                            """
                            INSERT INTO "ARCF_SUBMISSION_LINES" (
                                "SUB_LINE_ID", "SUBMISSION_ID", "CURRENCY", "HORIZON",
                                "TARGET_MONTH", "AI_BASELINE_DC", "BP_VALUE_DC",
                                "BP_DELTA_DC", "BP_DELTA_PCT", "IS_EDITED",
                                "EDIT_SOURCE", "AI_INVOICES_DC", "BP_INVOICES_DC",
                                "INVOICES_EDIT_SOURCE"
                            ) VALUES (
                                :id, :sid, :ccy, 1, :tm, :ai, :ai, 0.0, 0.0, :f, 'AI_PREFILLED',
                                :ai_inv, :ai_inv, 'AI_PREFILLED'
                            )
                            """
                        ),
                        {
                            "id": new_id(),
                            "sid": new_sid,
                            "ccy": ccy,
                            "tm": fl["target_month"],
                            "ai": ai_val,
                            "f": _bool_param(conn, False),
                            "ai_inv": ai_inv,
                        },
                    )

        if org_detail is not None:
            for od in org_detail:
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_ORG_DETAIL" (
                            "DETAIL_ID", "ORIGIN_CYCLE", "SALES_ORG", "HORIZON_K",
                            "ISSUE_MONTH", "PLAN_EUR", "ALPHA", "ALPHA_SOURCE",
                            "EXPECTED_EUR", "B_EUR", "C_EUR", "SNAPSHOT_DATE", "SNAPSHOT_AGE_DAYS",
                            "UNSPLIT_EUR", "RAW_C_EUR", "BILLED_EUR", "IS_NEGATIVE", "PLAN_VERSION",
                            "N_MONTHS", "R_ORG", "R_TOTAL", "W", "RATIO_SD", "COMPANY_CODE", "RUN_ID"
                        ) VALUES (
                            :id, :cycle, :sorg, :hk, :im, :plan, :alpha, :asrc,
                            :exp, :b, :c, :sdate, :sage,
                            :unsplit, :raw_c, :billed, :is_neg, :pver,
                            :n_months, :r_org, :r_total, :w, :ratio_sd, :co, :rid
                        )
                        """
                    ),
                    {
                        "id": new_id(),
                        "cycle": origin_cycle,
                        "sorg": str(od["sales_org"]),
                        "hk": int(od["horizon_k"]),
                        "im": str(od["issue_month"]),
                        "plan": round(float(od["plan_eur"]), 2),
                        "alpha": round(float(od["alpha"]), 6),
                        "asrc": str(od["alpha_source"]),
                        "exp": round(float(od["expected_eur"]), 2),
                        "b": round(float(od["b_eur"]), 2),
                        "c": round(float(od["c_eur"]), 2),
                        "sdate": od.get("snapshot_date"),
                        "sage": od.get("snapshot_age_days"),
                        "unsplit": _round_opt(od.get("unsplit_eur")),
                        "raw_c": _round_opt(od.get("raw_c_eur")),
                        "billed": _round_opt(od.get("billed_eur")),
                        "is_neg": None if od.get("is_negative") is None else _bool_param(conn, bool(od["is_negative"])),
                        "pver": od.get("plan_version"),
                        "n_months": od.get("n_months"),
                        "r_org": od.get("r_org"),
                        "r_total": od.get("r_total"),
                        "w": od.get("w"),
                        "ratio_sd": od.get("ratio_sd"),
                        "co": company_code,
                        "rid": run_id,
                    },
                )

        if drilldown_items is not None:
            conn.execute(
                text(
                    'DELETE FROM "ARCF_DRILLDOWN_ITEMS" '
                    'WHERE "ORIGIN_CYCLE" = :cycle AND "COMPANY_CODE" = :co'
                ),
                {"cycle": origin_cycle, "co": company_code},
            )
            for item in drilldown_items:
                conn.execute(
                    text(
                        """
                        INSERT INTO "ARCF_DRILLDOWN_ITEMS" (
                            "ITEM_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "CURRENCY",
                            "LAYER", "ACCOUNT_ID", "ITEM_COUNT", "OPEN_AMOUNT_DC",
                            "OPEN_AMOUNT_EUR", "PREDICTED_H1_DC", "AVG_PAYMENT_DELAY_DAYS",
                            "SHARE_OF_LAYER_PCT"
                        ) VALUES (
                            :id, :cycle, :co, :ccy, :layer, :acct, :cnt,
                            :amt_dc, :amt_eur, :pred_dc, :delay, :share
                        )
                        """
                    ),
                    {
                        "id": new_id(),
                        "cycle": origin_cycle,
                        "co": company_code,
                        "ccy": str(item["currency"]),
                        "layer": str(item.get("layer", "OPEN_INVOICES")),
                        "acct": str(item["account_id"]),
                        "cnt": int(item.get("item_count") or 0),
                        "amt_dc": round(float(item["open_amount_dc"]), 2),
                        "amt_eur": round(float(item["open_amount_eur"]), 2),
                        "pred_dc": round(float(item["predicted_h1_dc"]), 2),
                        "delay": item.get("avg_payment_delay_days"),
                        "share": item.get("share_of_layer_pct"),
                    },
                )

        write_audit_event(
            conn,
            origin_cycle=origin_cycle,
            company_code=company_code,
            actor_user=actor_user,
            actor_role=actor_role,
            action="MODEL_RUN_CREATED",
            entity_type="FORECAST_RUN",
            entity_id=run_id,
            payload={
                "variant": run_meta["variant"],
                "band_method": run_meta["band_method"],
                "with_unlinked": bool(run_meta["with_unlinked"]),
                "run_type": run_meta.get("run_type", "RECALIBRATE"),
                "lines_count": len(lines),
            },
        )
    return run_id


def reset_active_demo_cycle(
    origin_cycle: str, company_code: str, actor_user: str, actor_role: str
) -> Dict[str, Any]:
    """Reset the active cycle (demo/public/local only) back to clean v1 DRAFT matching latest AI run."""
    ensure_hana_ready()
    engine = get_engine()
    run = get_latest_run(origin_cycle, company_code)
    if not run:
        raise KeyError(f"No active forecast run found for cycle {origin_cycle}")
    h1_lines = get_forecast_lines(run["run_id"], horizon=1)

    with engine.begin() as conn:
        subs = _fetch_all(
            conn,
            'SELECT "SUBMISSION_ID" FROM "ARCF_SUBMISSIONS" WHERE "ORIGIN_CYCLE" = :c AND "COMPANY_CODE" = :co',
            {"c": origin_cycle, "co": company_code},
        )
        for s in subs:
            conn.execute(
                text('DELETE FROM "ARCF_SUBMISSION_LINES" WHERE "SUBMISSION_ID" = :sid'),
                {"sid": s["submission_id"]},
            )
        conn.execute(
            text('DELETE FROM "ARCF_APPROVALS" WHERE "ORIGIN_CYCLE" = :c AND "COMPANY_CODE" = :co'),
            {"c": origin_cycle, "co": company_code},
        )
        conn.execute(
            text('DELETE FROM "ARCF_SUBMISSIONS" WHERE "ORIGIN_CYCLE" = :c AND "COMPANY_CODE" = :co'),
            {"c": origin_cycle, "co": company_code},
        )
        conn.execute(
            text(
                """
                DELETE FROM "ARCF_NOTIFICATION_READS" WHERE "NOTIFICATION_ID" IN (
                    SELECT "NOTIFICATION_ID" FROM "ARCF_NOTIFICATIONS"
                    WHERE "ORIGIN_CYCLE" = :c AND "COMPANY_CODE" = :co
                )
                """
            ),
            {"c": origin_cycle, "co": company_code},
        )
        conn.execute(
            text('DELETE FROM "ARCF_NOTIFICATIONS" WHERE "ORIGIN_CYCLE" = :c AND "COMPANY_CODE" = :co'),
            {"c": origin_cycle, "co": company_code},
        )

        new_sid = new_id()
        now_ts = _ts_param(conn)
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_SUBMISSIONS" (
                    "SUBMISSION_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "BG",
                    "RUN_ID", "VERSION_NO", "STATUS", "OWNER_USER",
                    "IS_CURRENT", "UPDATED_AT"
                ) VALUES (
                    :sid, :cycle, :co, :bg, :rid, 1, 'DRAFT', :owner, :t, :ts
                )
                """
            ),
            {
                "sid": new_sid,
                "cycle": origin_cycle,
                "co": company_code,
                "bg": run["bg"],
                "rid": run["run_id"],
                "owner": actor_user,
                "t": _bool_param(conn, True),
                "ts": now_ts,
            },
        )
        for fl in h1_lines:
            ai_val = round(float(fl["ai_total_dc"]), 2)
            ai_inv = _round_opt(fl.get("ai_invoices_dc"))
            conn.execute(
                text(
                    """
                    INSERT INTO "ARCF_SUBMISSION_LINES" (
                        "SUB_LINE_ID", "SUBMISSION_ID", "CURRENCY", "HORIZON",
                        "TARGET_MONTH", "AI_BASELINE_DC", "BP_VALUE_DC",
                        "BP_DELTA_DC", "BP_DELTA_PCT", "IS_EDITED", "EDIT_SOURCE",
                        "AI_INVOICES_DC", "BP_INVOICES_DC", "INVOICES_EDIT_SOURCE"
                    ) VALUES (
                        :id, :sid, :ccy, 1, :tm, :ai, :ai, 0.0, 0.0, :f, 'AI_PREFILLED',
                        :ai_inv, :ai_inv, 'AI_PREFILLED'
                    )
                    """
                ),
                {
                    "id": new_id(),
                    "sid": new_sid,
                    "ccy": fl["currency"],
                    "tm": fl["target_month"],
                    "ai": ai_val,
                    "f": _bool_param(conn, False),
                    "ai_inv": ai_inv,
                },
            )
        write_audit_event(
            conn,
            origin_cycle=origin_cycle,
            company_code=company_code,
            actor_user=actor_user,
            actor_role=actor_role,
            action="DEMO_CYCLE_RESET",
            entity_type="SUBMISSION",
            entity_id=new_sid,
            payload={"reset_to_run_id": run["run_id"]},
        )
    return get_submission_by_id(new_sid)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Persisted AI Guidance (ARCF_AI_GUIDANCE)
# ---------------------------------------------------------------------------


def get_latest_ai_guidance(
    *,
    run_id: str,
    currency: str,
    target_role: str,
    entry_source: str,
    focus_alert_id: str,
    state_fingerprint: str,
) -> Optional[Dict[str, Any]]:
    """Return the latest persisted AI guidance matching exact run and state fingerprint."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        row = _fetch_one(
            conn,
            """
            SELECT "GUIDANCE_ID", "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "CURRENCY",
                   "TARGET_ROLE", "ENTRY_SOURCE", "FOCUS_ALERT_ID", "STATE_FINGERPRINT",
                   "IS_LATEST", "MODEL_NAME", "TRIGGER_SOURCE", "GUIDANCE_JSON",
                   "TOOLS_USED_JSON", "SKILLS_USED_JSON", "LATENCY_MS",
                   "CREATED_BY", "CREATED_AT"
            FROM "ARCF_AI_GUIDANCE"
            WHERE "RUN_ID" = :run_id
              AND "CURRENCY" = :currency
              AND "TARGET_ROLE" = :target_role
              AND "ENTRY_SOURCE" = :entry_source
              AND "FOCUS_ALERT_ID" = :focus_alert_id
              AND "STATE_FINGERPRINT" = :state_fingerprint
              AND "IS_LATEST" = :is_latest
            ORDER BY "CREATED_AT" DESC
            """,
            {
                "run_id": run_id,
                "currency": currency.upper(),
                "target_role": target_role,
                "entry_source": entry_source,
                "focus_alert_id": focus_alert_id,
                "state_fingerprint": state_fingerprint,
                "is_latest": _bool_param(conn, True),
            },
        )
    if not row:
        return None
    row["guidance"] = json.loads(row["guidance_json"])
    row["tools_used"] = json.loads(row["tools_used_json"] or "[]")
    row["skills_used"] = json.loads(row["skills_used_json"] or "[]")
    return row


def save_ai_guidance(
    *,
    run_id: str,
    origin_cycle: str,
    company_code: str,
    currency: str,
    target_role: str,
    entry_source: str,
    focus_alert_id: str,
    state_fingerprint: str,
    model_name: str,
    trigger_source: str,
    guidance: Dict[str, Any],
    tools_used: Sequence[str],
    skills_used: Sequence[str],
    latency_ms: Optional[int],
    created_by: str,
) -> Dict[str, Any]:
    """Persist one AI guidance card in HANA, superseding any prior latest row for the same key."""
    ensure_hana_ready()
    engine = get_engine()
    guidance_id = new_id()
    ccy = currency.upper()
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE "ARCF_AI_GUIDANCE"
                SET "IS_LATEST" = :f
                WHERE "RUN_ID" = :run_id
                  AND "CURRENCY" = :currency
                  AND "TARGET_ROLE" = :target_role
                  AND "ENTRY_SOURCE" = :entry_source
                  AND "FOCUS_ALERT_ID" = :focus_alert_id
                  AND "IS_LATEST" = :t
                """
            ),
            {
                "f": _bool_param(conn, False),
                "t": _bool_param(conn, True),
                "run_id": run_id,
                "currency": ccy,
                "target_role": target_role,
                "entry_source": entry_source,
                "focus_alert_id": focus_alert_id,
            },
        )
        now_ts = _ts_param(conn)
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_AI_GUIDANCE" (
                    "GUIDANCE_ID", "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "CURRENCY",
                    "TARGET_ROLE", "ENTRY_SOURCE", "FOCUS_ALERT_ID", "STATE_FINGERPRINT",
                    "IS_LATEST", "MODEL_NAME", "TRIGGER_SOURCE", "GUIDANCE_JSON",
                    "TOOLS_USED_JSON", "SKILLS_USED_JSON", "LATENCY_MS",
                    "CREATED_BY", "CREATED_AT"
                ) VALUES (
                    :guidance_id, :run_id, :origin_cycle, :company_code, :currency,
                    :target_role, :entry_source, :focus_alert_id, :state_fingerprint,
                    :is_latest, :model_name, :trigger_source, :guidance_json,
                    :tools_used_json, :skills_used_json, :latency_ms,
                    :created_by, :created_at
                )
                """
            ),
            {
                "guidance_id": guidance_id,
                "run_id": run_id,
                "origin_cycle": origin_cycle,
                "company_code": company_code,
                "currency": ccy,
                "target_role": target_role,
                "entry_source": entry_source,
                "focus_alert_id": focus_alert_id,
                "state_fingerprint": state_fingerprint,
                "is_latest": _bool_param(conn, True),
                "model_name": model_name,
                "trigger_source": trigger_source,
                "guidance_json": json.dumps(guidance, ensure_ascii=False),
                "tools_used_json": json.dumps(list(tools_used), ensure_ascii=False),
                "skills_used_json": json.dumps(list(skills_used), ensure_ascii=False),
                "latency_ms": int(latency_ms) if latency_ms is not None else None,
                "created_by": created_by,
                "created_at": now_ts,
            },
        )
    stored = get_latest_ai_guidance(
        run_id=run_id,
        currency=ccy,
        target_role=target_role,
        entry_source=entry_source,
        focus_alert_id=focus_alert_id,
        state_fingerprint=state_fingerprint,
    )
    if stored is not None:
        return stored
    return {
        "guidance_id": guidance_id,
        "run_id": run_id,
        "origin_cycle": origin_cycle,
        "company_code": company_code,
        "currency": ccy,
        "target_role": target_role,
        "entry_source": entry_source,
        "focus_alert_id": focus_alert_id,
        "state_fingerprint": state_fingerprint,
        "is_latest": True,
        "model_name": model_name,
        "trigger_source": trigger_source,
        "guidance": guidance,
        "tools_used": list(tools_used),
        "skills_used": list(skills_used),
        "latency_ms": latency_ms,
        "created_by": created_by,
        "created_at": _utc_now().isoformat() + "Z",
    }


def list_ready_guidance_alert_ids(
    run_id: str,
    target_role: str = "hedge_manager",
) -> set[str]:
    """Return focus_alert_ids that already have a persisted latest AI guidance row for this run."""
    ensure_hana_ready()
    engine = get_engine()
    with engine.connect() as conn:
        rows = _fetch_all(
            conn,
            """
            SELECT DISTINCT "FOCUS_ALERT_ID"
            FROM "ARCF_AI_GUIDANCE"
            WHERE "RUN_ID" = :run_id
              AND "TARGET_ROLE" = :target_role
              AND "IS_LATEST" = :is_latest
              AND "FOCUS_ALERT_ID" <> 'NONE'
            """,
            {
                "run_id": run_id,
                "target_role": target_role,
                "is_latest": _bool_param(conn, True),
            },
        )
    return {str(r["focus_alert_id"]) for r in rows if r.get("focus_alert_id")}
