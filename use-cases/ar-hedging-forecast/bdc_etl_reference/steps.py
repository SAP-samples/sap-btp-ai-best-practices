"""Steps of the data load: invoices and bank, customer names, orders, sales plan and exchange rates.

Each step builds its tables in memory and writes them in one transaction. The tables that later steps need travel in
``LoadState``, so nothing is read twice in a complete load.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import text

from .calendar_builder import build_cycle_calendar
from .config import EtlConfig
from .csv_io import log_step, read_sap_table_filtered
from .customer_master import build_customer_master
from .database import get_engine, read_table
from .demand_plan import build_demand_plan_data_product, plan_load_messages
from .fi_bank.controls import ControlResult
from .fi_bank.loader import build_fi_data_products, load_raw_frames_from_dir
from .fx_loader import load_fx_rates_to_hana
from .load_log import LoadLog
from .sd_orders import build_sd_data_products, enrich_invoices_with_sales_orgs
from .table_writer import bulk_write_table

DATE_COLUMNS = ("POSTING_DATE", "ENTRY_DATE", "DOCUMENT_DATE", "CLEARING_DATE", "NET_DUE_DATE")


class ControlsFailedError(RuntimeError):
    """A data control failed; nothing was written."""


@dataclass
class LoadState:
    """What the steps of one load share.

    Attributes:
        config: ETL configuration.
        extract_dir, forecast_dir, fx_dir: folders of the extracts.
        calendar_csv: file with the cut-offs, if any.
        replace: delete the rows of the company code before writing.
        default_cutoff_day: day of the generated cut-offs.
        currencies: currencies of the exchange rates (default: the ones of the invoices).
        with_orders: whether the order step runs in the same load.
        log: record of the load.
        counts: rows written per table.
        invoices, calendar, headers: tables of the FI step, for the next steps.
    """

    config: EtlConfig
    extract_dir: Path
    forecast_dir: Optional[Path]
    fx_dir: Path
    calendar_csv: Optional[Path]
    replace: bool
    default_cutoff_day: int
    currencies: Optional[List[str]]
    with_orders: bool
    log: LoadLog
    counts: Dict[str, int] = field(default_factory=dict)
    invoices: Optional[pd.DataFrame] = None
    calendar: Optional[pd.DataFrame] = None
    headers: Optional[pd.DataFrame] = None

    @property
    def company_code(self) -> str:
        """Company code of the load."""
        return self.config.company_code.strip().upper()

    def write(self, conn, table: str, df: pd.DataFrame, *, replace: Optional[bool] = None) -> None:
        """Write one table and count its rows.

        Args:
            conn: connection inside a transaction.
            table: contract table.
            df: rows.
            replace: overrides the option of the load.
        """
        self.log.wrote = True
        self.counts[table] = bulk_write_table(
            conn, table, df, company_code=self.company_code, replace=self.replace if replace is None else replace,
            chunk_rows=self.config.insert_chunk_rows, progress=self.config.progress,
        )

    def rows_since(self, before: Dict[str, int]) -> int:
        """Rows written after a point of the load."""
        return sum(n for t, n in self.counts.items() if before.get(t) != n)


def print_controls(controls: List[ControlResult], max_rows: int = 10) -> bool:
    """Print the control results with their tables.

    Args:
        controls: results.
        max_rows: rows shown per table.

    Returns:
        True when no control failed.
    """
    print("\n--- FI / Bank Data Controls ---")
    for control in controls:
        print(f"  [{'PASS' if control.passed else 'FAIL'}] {control.name}: {control.summary}")
        for warning in control.warnings[:max_rows]:
            print(f"         WARN: {warning}")
        if len(control.warnings) > max_rows:
            print(f"         ... and {len(control.warnings) - max_rows} more warnings (all of them in ARCF_DP_LOAD_LOG.CONTROLS)")
        for name in ("groups", "drivers", "skipped"):
            table = control.details.get(name)
            if table is not None and len(table):
                print(f"         {name}:")
                print("\n".join("           " + line for line in table.head(max_rows).to_string(index=False).splitlines()))
    return all(c.passed for c in controls)


def _last_day(values: pd.Series) -> Optional[str]:
    """Latest date of a column as text, None without dates."""
    last = pd.to_datetime(values, errors="coerce").max()
    return None if pd.isna(last) else last.strftime("%Y-%m-%d")


def data_until(headers: pd.DataFrame, bank_lines: pd.DataFrame) -> Optional[str]:
    """Last day that both the documents and the bank statements cover.

    Args:
        headers: document headers with CPUDT.
        bank_lines: bank statement lines with AZDAT.

    Returns:
        The earlier of the last entry date and the last statement date; None when one of them is not known.
    """
    days = [_last_day(headers["CPUDT"]) if len(headers) else None, _last_day(bank_lines["AZDAT"]) if len(bank_lines) else None]
    return None if None in days else min(d for d in days if d is not None)


def run_fi(state: LoadState) -> Dict[str, Any]:
    """Invoices, payment events, credits, bank receipts, payment terms and calendar.

    Args:
        state: load.

    Returns:
        ``data_until`` and ``controls`` for the load log.

    Raises:
        FileNotFoundError: no customer items of the company code.
        ControlsFailedError: a control failed in strict mode.
    """
    config, co = state.config, state.company_code
    log_step(f"[FI+Bank] Loading raw FI/Bank extracts from {state.extract_dir} for {co} ...")
    raw = load_raw_frames_from_dir(state.extract_dir, config)
    if raw.items.empty:
        raise FileNotFoundError(f"No BSID/BSAD rows found for company {co} under {state.extract_dir}")
    result = build_fi_data_products(raw, config)
    if not print_controls(result.controls) and config.strict:
        failed = "; ".join(f"{c.name}: {c.summary}" for c in result.controls if not c.passed)
        raise ControlsFailedError(f"Data controls failed, nothing was written (--no-strict loads anyway). {failed}")
    state.headers = result.bkpf_headers
    state.calendar = build_cycle_calendar(
        co, calendar_csv=state.calendar_csv, dp_invoice=result.dp_invoice, cutoff_mode=config.cutoff_mode, default_cutoff_day=state.default_cutoff_day
    )
    state.invoices = result.dp_invoice
    if state.with_orders:  # the sales organisations are added before the invoices are written once
        state.invoices = enrich_invoices_with_sales_orgs(
            state.extract_dir, state.invoices, bkpf_headers=state.headers, company_code=co, progress=config.progress
        )
    with get_engine().begin() as conn:
        state.write(conn, "ARCF_DP_INVOICE", state.invoices)
        state.write(conn, "ARCF_DP_PAYMENT_EVENT", result.dp_events)
        state.write(conn, "ARCF_DP_CREDIT_ALLOCATION", result.dp_credits)
        state.write(conn, "ARCF_DP_BANK_ACTUALS_MONTHLY", result.dp_bank_actuals)
        state.write(conn, "ARCF_DP_CUSTOMER_TERMS", result.dp_customer_terms)
        state.write(conn, "ARCF_DP_PAYMENT_TERMS", result.dp_payment_terms)
        state.write(conn, "ARCF_DP_CYCLE_CALENDAR", state.calendar)
    return {"data_until": data_until(raw.headers, raw.bank_lines), "controls": result.controls}


def run_customers(state: LoadState) -> Dict[str, Any]:
    """Customer names (KNA1.NAME1) of the company code's customers, for display only.

    The table is a snapshot of the master data: the rows of the company code are always replaced, whatever
    ``--replace`` says. The step reads only KNA1 and KNB1, so it can run alone (``--steps customers``)
    without reloading the invoices.

    Args:
        state: load.

    Returns:
        ``data_until`` (None: master data has no date) for the load log.
    """
    co = state.company_code
    log_step(f"[Customers] Loading customer names (KNA1.NAME1) from {state.extract_dir} for {co} ...")
    kna1 = read_sap_table_filtered(state.extract_dir, "KNA1", usecols={"KUNNR", "NAME1"})
    knb1 = read_sap_table_filtered(state.extract_dir, "KNB1", usecols={"BUKRS", "KUNNR"}, company_code=co)
    master = build_customer_master(kna1, knb1, co)
    named = int(master["CUSTOMER_NAME"].notna().sum()) if len(master) else 0
    log_step(f"[Customers] {len(master):,} customers of {co}, {named:,} with a name")
    with get_engine().begin() as conn:
        state.write(conn, "ARCF_DP_CUSTOMER_MASTER", master, replace=True)
    return {"data_until": None}


def stored_invoices(company_code: str) -> pd.DataFrame:
    """Invoices already in the database, with typed columns.

    Args:
        company_code: company code.

    Returns:
        Rows of ``ARCF_DP_INVOICE``; empty when there are none.
    """
    inv = read_table("ARCF_DP_INVOICE", company_code, "ITEM_KEY")
    if inv.empty:
        return pd.DataFrame()
    for c in DATE_COLUMNS:
        inv[c] = pd.to_datetime(inv[c], errors="coerce")
    for c in ("AMOUNT_DC", "AMOUNT_LC"):
        inv[c] = pd.to_numeric(inv[c], errors="coerce").fillna(0.0)
    for c in ("IS_REVERSED", "IN_WINDOW"):
        inv[c] = inv[c].astype(bool)
    inv["SALES_ORG"] = inv["SALES_ORG"].fillna("").astype(str).str.strip()
    inv["CURRENCY"] = inv["CURRENCY"].fillna("").astype(str).str.strip().str.upper()
    return inv


def run_sd(state: LoadState) -> Dict[str, Any]:
    """Open-order snapshots, invoice-order links and sales organisations of the invoices.

    Args:
        state: load. Without a FI step in the same load, invoices and calendar are read from the database.

    Returns:
        ``data_until`` for the load log.
    """
    config, co = state.config, state.company_code
    log_step(f"[SD+CDPOS] Reconstructing point-in-time open orders and billing links for {co} ...")
    if state.invoices is None:
        state.invoices = stored_invoices(co)
        if not state.invoices.empty:
            state.invoices = enrich_invoices_with_sales_orgs(state.extract_dir, state.invoices, company_code=co)
            with get_engine().begin() as conn:
                state.write(conn, "ARCF_DP_INVOICE", state.invoices, replace=True)
    if state.calendar is None:
        state.calendar = read_table("ARCF_DP_CYCLE_CALENDAR", co, "ORIGIN_CYCLE")
        if state.calendar.empty:
            state.calendar = build_cycle_calendar(
                co, calendar_csv=state.calendar_csv, dp_invoice=state.invoices, cutoff_mode=config.cutoff_mode,
                default_cutoff_day=state.default_cutoff_day,
            )
            if not state.calendar.empty:
                with get_engine().begin() as conn:
                    state.write(conn, "ARCF_DP_CYCLE_CALENDAR", state.calendar)
    snapshots, links = build_sd_data_products(state.extract_dir, state.invoices, state.calendar, config, bkpf_headers=state.headers)
    with get_engine().begin() as conn:
        state.write(conn, "ARCF_DP_OPEN_ORDER_SNAPSHOT", snapshots)
        state.write(conn, "ARCF_DP_INVOICE_ORDER_LINK", links)
    return {"data_until": _last_day(snapshots["SNAPSHOT_DATE"]) if len(snapshots) else None}


def run_plan(state: LoadState) -> Dict[str, Any]:
    """Sales plan snapshots.

    Args:
        state: load.

    Returns:
        ``data_until`` for the load log.
    """
    log_step(f"[DemandPlan] Loading demand plan snapshots from {state.forecast_dir} for {state.company_code} ...")
    plan = build_demand_plan_data_product(state.forecast_dir, state.config)
    for message in plan_load_messages(plan, state.config):
        log_step(f"[DemandPlan] {message}")
    with get_engine().begin() as conn:
        state.write(conn, "ARCF_DP_DEMAND_PLAN", plan)
    return {"data_until": _last_day(plan["SNAPSHOT_DATE"]) if len(plan) else None}


def run_fx(state: LoadState) -> Dict[str, Any]:
    """Monthly exchange rates from the rate tables and from the documents.

    Args:
        state: load.

    Returns:
        ``data_until`` for the load log.
    """
    config, co = state.config, state.company_code
    log_step(f"[FX] Resolving TCURR/TCURF/TCURV and BKPF.KURSF from {state.fx_dir} for {co} ...")
    currencies = list(state.currencies) if state.currencies else None
    if not currencies and state.invoices is not None and not state.invoices.empty and "CURRENCY" in state.invoices.columns:
        found = state.invoices["CURRENCY"].dropna().astype(str).str.strip().str.upper()
        currencies = sorted({c for c in found if c and c != config.local_ccy.upper()})
    end = None
    if state.calendar is not None and not state.calendar.empty:
        last_cut = pd.to_datetime(state.calendar["CUTOFF_DATE"], errors="coerce").max()
        if pd.notna(last_cut):
            end = (last_cut + pd.offsets.MonthEnd(6)).strftime("%Y-%m-%d")
    with get_engine().begin() as conn:
        state.log.wrote = True
        if state.replace:
            conn.execute(text('DELETE FROM "ARCF_FX_RATE_MONTHLY" WHERE "COMPANY_CODE" = :co'), {"co": co})
        written = load_fx_rates_to_hana(
            company_code=co, fx_dir=state.fx_dir, extract_dir=state.extract_dir, currencies=currencies, local_ccy=config.local_ccy,
            base_rate_type=config.base_rate_type, start=config.fx_start, end=end, bkpf_headers=state.headers, conn=conn, progress=config.progress,
        )
        state.counts["ARCF_FX_RATE_MONTHLY"] = sum(written.values())
    return {"data_until": None}


# Steps that only feed the screens (no forecast input): a failed load of them never blocks a forecast
# (app/forecasting/preflight.py reads the same names).
DISPLAY_ONLY_STEPS = ("customers",)

STEPS = {"fi": run_fi, "customers": run_customers, "sd": run_sd, "plan": run_plan, "fx": run_fx}
