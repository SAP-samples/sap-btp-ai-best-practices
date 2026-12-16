"""Load raw FI/Bank SAP CSV extracts and build canonical ``ARCF_DP_*`` FI & Bank Data Products."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import EtlConfig
from ..csv_io import duckdb_available, log_step, norm_id, read_sap_table_filtered
from .bank_link import build_bank_links, has_customer_posting
from .bank_split import split_untraced_cash
from .controls import ControlResult, run_controls
from .invoices import RawFrames, build_credit_allocations, build_invoices
from .outcomes import build_payment_events
from .type_conversion import to_date, to_number

ITEM_COLUMNS: set[str] = {
    "BUKRS", "KUNNR", "BELNR", "GJAHR", "BUZEI", "BLART", "BSCHL", "SHKZG", "WRBTR", "DMBTR",
    "WAERS", "BUDAT", "BLDAT", "ZFBDT", "ZBD1T", "ZBD2T", "ZBD3T", "ZTERM", "AUGBL", "AUGGJ",
    "AUGDT", "REBZG", "REBZJ", "REBZZ", "VBUND", "HKONT", "GKART", "GHKON", "ZUONR", "XBLNR",
}
ITEM_DATES = ("BUDAT", "BLDAT", "ZFBDT", "AUGDT")
BKPF_COLUMNS: set[str] = {
    "BUKRS", "BELNR", "GJAHR", "BLART", "TCODE", "USNAM", "BUDAT", "CPUDT",
    "STBLG", "STJAH", "AWKEY", "WAERS", "KURSF",
}
FEBEP_COLUMNS: set[str] = {
    "KUKEY", "ESNUM", "BELNR", "NBBLN", "GJAHR", "VALUT", "KWBTR", "KWAER", "EPVOZ", "VGINT",
}
FEBKO_COLUMNS: set[str] = {"KUKEY", "BUKRS", "HBKID", "HKTID", "AZDAT", "WAERS"}
T052_COLUMNS: tuple[str, ...] = (
    "ZTERM", "ZTAGG", "ZDART", "ZFAEL", "ZMONA", "ZTAG1", "ZTAG2", "ZTAG3", "ZSTG1", "ZSMN1",
)


@dataclass
class FiBankResult:
    """Output bundle of the FI + Bank ETL step."""

    dp_invoice: pd.DataFrame
    dp_events: pd.DataFrame
    dp_credits: pd.DataFrame
    dp_bank_actuals: pd.DataFrame
    dp_customer_terms: pd.DataFrame
    dp_payment_terms: pd.DataFrame
    controls: list[ControlResult]
    split_summary: dict
    raw_invoices: pd.DataFrame
    raw_events: pd.DataFrame
    bkpf_headers: pd.DataFrame


def _ensure_cols(df: pd.DataFrame, cols: set[str] | tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = None
    return out


def load_raw_frames_from_dir(extract_dir: Path, config: EtlConfig) -> RawFrames:
    """Stream raw FI/Bank SAP CSVs from ``extract_dir`` filtered to ``config.company_code``."""
    co = config.company_code.strip().upper()
    engine_label = "DuckDB" if duckdb_available() else "pandas"
    if config.progress:
        log_step(f"  FI CSV reader engine: {engine_label}")

    # 1. BSID (OPEN) + BSAD (CLEARED)
    item_frames: list[pd.DataFrame] = []
    for tbl, status in (("BSID", "OPEN"), ("BSAD", "CLEARED")):
        t0 = time.monotonic()
        df = read_sap_table_filtered(extract_dir, tbl, usecols=ITEM_COLUMNS, company_code=co)
        if config.progress:
            log_step(f"  loaded {tbl}: {len(df):,} rows ({time.monotonic() - t0:.1f}s)")
        if not df.empty:
            df = _ensure_cols(df, ITEM_COLUMNS)
            df["ITEM_STATUS"] = status
            item_frames.append(df)
    if item_frames:
        t0 = time.monotonic()
        items = pd.concat(item_frames, ignore_index=True)
        items = items.drop_duplicates(["BUKRS", "GJAHR", "BELNR", "BUZEI"], keep="last")
        for col in ("BELNR", "AUGBL", "REBZG"):
            items[col] = items[col].where(items[col].isna(), norm_id(items[col], 10))
        items["KUNNR"] = items["KUNNR"].where(items["KUNNR"].isna(), norm_id(items["KUNNR"], 10))
        for col in ITEM_DATES:
            items[col] = to_date(items[col])
        for col in ("WRBTR", "DMBTR"):
            items[col] = to_number(items[col])
        items = items.reset_index(drop=True)
        if config.progress:
            log_step(f"  typed BSID+BSAD combined: {len(items):,} items ({time.monotonic() - t0:.1f}s)")
    else:
        items = pd.DataFrame(columns=sorted(ITEM_COLUMNS) + ["ITEM_STATUS"])

    # 2. BKPF headers (includes WAERS & KURSF so Step 4 FX reuses it without re-reading BKPF)
    t0 = time.monotonic()
    headers = read_sap_table_filtered(extract_dir, "BKPF", usecols=BKPF_COLUMNS, company_code=co)
    headers = _ensure_cols(headers, BKPF_COLUMNS)
    if not headers.empty:
        headers["BELNR"] = headers["BELNR"].where(headers["BELNR"].isna(), norm_id(headers["BELNR"], 10))
        headers["STBLG"] = headers["STBLG"].where(headers["STBLG"].isna(), norm_id(headers["STBLG"], 10))
        for col in ("BUDAT", "CPUDT"):
            headers[col] = to_date(headers[col])
    if config.progress:
        log_step(f"  loaded BKPF: {len(headers):,} rows ({time.monotonic() - t0:.1f}s)")

    # 3. FEBKO + FEBEP bank statement lines
    t0 = time.monotonic()
    febko = read_sap_table_filtered(extract_dir, "FEBKO", usecols=FEBKO_COLUMNS, company_code=co)
    febko = _ensure_cols(febko, FEBKO_COLUMNS)
    kukeys = set(febko["KUKEY"].dropna().astype(str).str.strip()) if not febko.empty else set()

    if kukeys:
        febep = read_sap_table_filtered(
            extract_dir,
            "FEBEP",
            usecols=FEBEP_COLUMNS,
            in_filter=("KUKEY", kukeys, 0),
        )
    else:
        febep = pd.DataFrame(columns=sorted(FEBEP_COLUMNS))
    febep = _ensure_cols(febep, FEBEP_COLUMNS)

    if not febep.empty and not febko.empty:
        bank = febep.merge(febko, on="KUKEY", how="inner")
        bank["NBBLN"] = bank["NBBLN"].where(
            bank["NBBLN"].isna() | (bank["NBBLN"].astype(str).str.strip().isin(["", "-"])),
            norm_id(bank["NBBLN"], 10),
        )
        bank["VALUT"] = to_date(bank["VALUT"])
        bank["AZDAT"] = to_date(bank["AZDAT"])
        bank["KWBTR"] = to_number(bank["KWBTR"])
    else:
        bank = pd.DataFrame(columns=sorted(FEBEP_COLUMNS | FEBKO_COLUMNS))
    if config.progress:
        log_step(f"  loaded FEBKO+FEBEP: {len(bank):,} bank lines ({time.monotonic() - t0:.1f}s)")

    # 4. KNA1 (customer master)
    t0 = time.monotonic()
    customers = read_sap_table_filtered(extract_dir, "KNA1", usecols={"KUNNR", "LAND1", "VBUND"})
    customers = _ensure_cols(customers, {"KUNNR", "LAND1", "VBUND"})
    if not customers.empty:
        customers["KUNNR"] = customers["KUNNR"].where(customers["KUNNR"].isna(), norm_id(customers["KUNNR"], 10))
        if not items.empty:
            ic_cust = set(customers.loc[customers["VBUND"].notna(), "KUNNR"])
            if ic_cust:
                items.loc[items["VBUND"].isna() & items["KUNNR"].isin(ic_cust), "VBUND"] = "IC"

    # 5. KNB1 (company-code customer payment terms)
    knb1 = read_sap_table_filtered(extract_dir, "KNB1", usecols={"BUKRS", "KUNNR", "ZTERM"}, company_code=co)
    knb1 = _ensure_cols(knb1, {"BUKRS", "KUNNR", "ZTERM"})
    if not knb1.empty:
        knb1["KUNNR"] = knb1["KUNNR"].where(knb1["KUNNR"].isna(), norm_id(knb1["KUNNR"], 10))

    # 6. T052 (payment terms master)
    terms = read_sap_table_filtered(extract_dir, "T052", usecols=set(T052_COLUMNS))
    terms = _ensure_cols(terms, set(T052_COLUMNS))
    if config.progress:
        log_step(
            f"  loaded masters KNA1={len(customers):,}, KNB1={len(knb1):,}, T052={len(terms):,} "
            f"({time.monotonic() - t0:.1f}s)"
        )

    return RawFrames(
        items=items,
        headers=headers,
        bank_lines=bank,
        customers=customers,
        terms=terms,
        customer_company=knb1,
    )


def build_monthly_bank_actuals(bank_lines: pd.DataFrame, company_code: str) -> pd.DataFrame:
    """Build ``ARCF_DP_BANK_ACTUALS_MONTHLY`` from typed ``FEBEP + FEBKO`` rows."""
    cols = ["COMPANY_CODE", "VALUE_MONTH", "CURRENCY", "ACTUAL_BANK_DC", "LINE_COUNT"]
    if bank_lines.empty:
        return pd.DataFrame(columns=cols)

    co = company_code.strip().upper()
    b = bank_lines.copy()
    mask = (
        (b["BUKRS"].fillna("").astype(str).str.strip().str.upper() == co)
        & (b["EPVOZ"].fillna("").astype(str).str.strip().str.upper() == "H")
        & has_customer_posting(b["NBBLN"])
    )
    if "VGINT" in b.columns and b["VGINT"].notna().any():
        mask = mask & (b["VGINT"].fillna("").astype(str).str.strip().str.upper() == "AB01")
    sub = b[mask].copy()
    sub = sub[sub["VALUT"].notna()].copy()
    if sub.empty:
        return pd.DataFrame(columns=cols)

    sub["VALUE_MONTH"] = pd.to_datetime(sub["VALUT"]).dt.strftime("%Y-%m")
    sub["CURRENCY"] = sub["KWAER"].fillna("").astype(str).str.strip().str.upper()
    sub["AMT"] = pd.to_numeric(sub["KWBTR"], errors="coerce").fillna(0.0)
    agg = sub.groupby(["VALUE_MONTH", "CURRENCY"], as_index=False).agg(
        ACTUAL_BANK_DC=("AMT", "sum"),
        LINE_COUNT=("AMT", "size"),
    )
    agg["COMPANY_CODE"] = co
    return agg[cols].sort_values(["VALUE_MONTH", "CURRENCY"]).reset_index(drop=True)


def _fmt_date(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, errors="coerce")
    return dt.dt.strftime("%Y-%m-%d").where(dt.notna(), None)


def group_credits(credits: pd.DataFrame, company_code: str) -> pd.DataFrame:
    """Rows of ``ARCF_DP_CREDIT_ALLOCATION``: credits per invoice and date they were known.

    The forecast only uses that sum, and the single credits are about twice as many rows. Every credit is
    rounded to cents before it is added up, so the totals are the ones of the single rows.

    Args:
        credits: single credit allocations.
        company_code: company code.

    Returns:
        One row per invoice and known date.
    """
    known = credits.dropna(subset=["KNOWN_DATE"])
    rows = pd.DataFrame(
        {
            "ROOT_INVOICE_KEY": known["ROOT_INVOICE_KEY"].astype(str),
            "KNOWN_DATE": _fmt_date(known["KNOWN_DATE"]),
            "CREDIT_AMOUNT_DC": pd.to_numeric(known["CREDIT_AMOUNT_DC"], errors="coerce").fillna(0.0).round(2),
            "CREDIT_AMOUNT_LC": pd.to_numeric(known["CREDIT_AMOUNT_LC"], errors="coerce").fillna(0.0).round(2),
        }
    )
    out = rows.groupby(["ROOT_INVOICE_KEY", "KNOWN_DATE"], as_index=False, sort=True)[["CREDIT_AMOUNT_DC", "CREDIT_AMOUNT_LC"]].sum().round(2)
    out.insert(0, "ALLOC_ID", [f"{company_code}-CR-{i:08d}" for i in range(len(out))])
    out.insert(1, "COMPANY_CODE", company_code)
    return out


def build_fi_data_products(raw: RawFrames, config: EtlConfig) -> FiBankResult:
    """Run full FI/Bank preparation and return DataFrames matching ``ARCF_DP_*`` contracts."""
    co = config.company_code.strip().upper()

    t0 = time.monotonic()
    invoices, items = build_invoices(raw, config)
    if config.progress:
        log_step(f"  built AR invoices & residual chains: {len(invoices):,} rows ({time.monotonic() - t0:.1f}s)")

    t0 = time.monotonic()
    credits = build_credit_allocations(items, invoices, raw.headers, max_hops=config.chain_max_hops)
    if config.progress:
        log_step(f"  built credit allocations: {len(credits):,} rows ({time.monotonic() - t0:.1f}s)")

    t0 = time.monotonic()
    links, c_status = build_bank_links(items, invoices, raw, max_chain_hops=config.chain_max_hops)
    if config.progress:
        log_step(f"  built bank links (DIRECT/INDIRECT/CHAIN): {len(links):,} rows ({time.monotonic() - t0:.1f}s)")

    t0 = time.monotonic()
    events_pre = build_payment_events(
        invoices,
        links,
        credits,
        items,
        raw.headers,
        chain_status=c_status,
        auto_clearing_users=config.auto_clearing_users,
        progress=config.progress,
    )
    if config.progress:
        log_step(f"  built payment events: {len(events_pre):,} rows ({time.monotonic() - t0:.1f}s)")

    t0 = time.monotonic()
    events, split_summary = split_untraced_cash(
        events_pre,
        links,
        invoices,
        items=items,
        headers=raw.headers,
        auto_clearing_users=config.auto_clearing_users,
    )
    controls = run_controls(
        invoices,
        items,
        links,
        events,
        config,
        events_before_split=events_pre,
        credits=credits,
        split_summary=split_summary,
    )
    if config.progress:
        log_step(f"  split untraced cash & ran the controls: {len(events):,} events ({time.monotonic() - t0:.1f}s)")

    # 1. ARCF_DP_INVOICE
    if not invoices.empty:
        dp_invoice = pd.DataFrame(
            {
                "ITEM_KEY": invoices["ITEM_KEY"].astype(str),
                "ROOT_INVOICE_KEY": invoices["ROOT_INVOICE_KEY"].astype(str),
                "COMPANY_CODE": co,
                "CUSTOMER_ID": invoices["KUNNR"].fillna("").astype(str).str.strip(),
                "CURRENCY": invoices["WAERS"].fillna("").astype(str).str.strip().str.upper(),
                "POSTING_DATE": _fmt_date(invoices["BUDAT"]),
                "ENTRY_DATE": _fmt_date(invoices["CPUDT"].fillna(invoices["BUDAT"])),
                "DOCUMENT_DATE": _fmt_date(invoices["BLDAT"]),
                "CLEARING_DATE": _fmt_date(invoices["AUGDT"]),
                "NET_DUE_DATE": _fmt_date(invoices["NET_DUE_DATE"].fillna(invoices["BUDAT"])),
                "PAYMENT_TERMS": invoices["ZTERM"].fillna("").astype(str).str.strip(),
                "AMOUNT_DC": pd.to_numeric(invoices["WRBTR"], errors="coerce").fillna(0.0).round(2),
                "AMOUNT_LC": pd.to_numeric(invoices["DMBTR"], errors="coerce").fillna(0.0).round(2),
                "ITEM_ROLE": invoices["ITEM_ROLE"].astype(str),
                "IS_REVERSED": invoices["IS_REVERSED"].astype(bool),
                "IN_WINDOW": invoices["IN_WINDOW"].fillna(False).astype(bool),
                "SALES_ORG": "",
                "SOLD_TO": "",
                "DIST_CHANNEL": "",
                "DIVISION": "",
            }
        )
    else:
        dp_invoice = pd.DataFrame(
            columns=[
                "ITEM_KEY", "ROOT_INVOICE_KEY", "COMPANY_CODE", "CUSTOMER_ID", "CURRENCY",
                "POSTING_DATE", "ENTRY_DATE", "DOCUMENT_DATE", "CLEARING_DATE", "NET_DUE_DATE",
                "PAYMENT_TERMS", "AMOUNT_DC", "AMOUNT_LC", "ITEM_ROLE", "IS_REVERSED", "IN_WINDOW",
                "SALES_ORG", "SOLD_TO", "DIST_CHANNEL", "DIVISION",
            ]
        )

    # 2. ARCF_DP_PAYMENT_EVENT
    if not events.empty:
        ev_reset = events.reset_index(drop=True)
        dp_events = pd.DataFrame(
            {
                "EVENT_ID": [f"{co}-EV-{i:08d}" for i in range(len(ev_reset))],
                "COMPANY_CODE": co,
                "ROOT_INVOICE_KEY": ev_reset["ROOT_INVOICE_KEY"].astype(str),
                "EVENT_TYPE": ev_reset["EVENT_TYPE"].astype(str),
                "LABEL_SOURCE": ev_reset["LABEL_SOURCE"].fillna("").astype(str),
                "EVENT_DATE": _fmt_date(ev_reset["EVENT_DATE"]),
                "KNOWN_DATE": _fmt_date(ev_reset["KNOWN_DATE"]),
                "PAID_AMOUNT_DC": pd.to_numeric(ev_reset["PAID_AMOUNT_DC"], errors="coerce").round(2),
                "PAID_AMOUNT_LC": pd.to_numeric(ev_reset["PAID_AMOUNT_LC"], errors="coerce").round(2),
            }
        )
    else:
        dp_events = pd.DataFrame(
            columns=[
                "EVENT_ID", "COMPANY_CODE", "ROOT_INVOICE_KEY", "EVENT_TYPE", "LABEL_SOURCE",
                "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_DC", "PAID_AMOUNT_LC",
            ]
        )

    # 3. ARCF_DP_CREDIT_ALLOCATION
    if not credits.empty:
        dp_credits = group_credits(credits, co)
    else:
        dp_credits = pd.DataFrame(
            columns=["ALLOC_ID", "COMPANY_CODE", "ROOT_INVOICE_KEY", "KNOWN_DATE", "CREDIT_AMOUNT_DC", "CREDIT_AMOUNT_LC"]
        )

    # 4. ARCF_DP_BANK_ACTUALS_MONTHLY
    dp_bank_actuals = build_monthly_bank_actuals(raw.bank_lines, co)

    # 5. ARCF_DP_CUSTOMER_TERMS (KNB1)
    if not raw.customer_company.empty:
        kn = raw.customer_company.dropna(subset=["KUNNR"]).copy()
        kn = kn[kn["ZTERM"].notna() & (kn["ZTERM"].astype(str).str.strip() != "")]
        kn = kn.drop_duplicates("KUNNR")
        dp_customer_terms = pd.DataFrame(
            {
                "COMPANY_CODE": co,
                "CUSTOMER_ID": kn["KUNNR"].astype(str).str.strip(),
                "PAYMENT_TERMS": kn["ZTERM"].astype(str).str.strip(),
            }
        ).reset_index(drop=True)
    else:
        dp_customer_terms = pd.DataFrame(columns=["COMPANY_CODE", "CUSTOMER_ID", "PAYMENT_TERMS"])

    # 6. ARCF_DP_PAYMENT_TERMS (T052)
    if not raw.terms.empty:
        t = raw.terms.dropna(subset=["ZTERM"]).copy()
        t["ZTERM"] = t["ZTERM"].astype(str).str.strip()
        t["ZTAGG"] = t["ZTAGG"].fillna("00").astype(str).str.strip()
        t = t.drop_duplicates(["ZTERM", "ZTAGG"])
        dp_payment_terms = pd.DataFrame(
            {
                "PAYMENT_TERMS": t["ZTERM"],
                "DAY_LIMIT": t["ZTAGG"],
                "BASELINE_RULE": t["ZDART"].fillna("").astype(str).str.strip(),
                "FIXED_DAY": t["ZFAEL"].fillna("0").astype(str).str.strip(),
                "ADD_MONTHS": t["ZMONA"].fillna("0").astype(str).str.strip(),
                "DAYS_1": t["ZTAG1"].fillna("0").astype(str).str.strip(),
                "DAYS_2": t["ZTAG2"].fillna("0").astype(str).str.strip(),
                "DAYS_3": t["ZTAG3"].fillna("0").astype(str).str.strip(),
                "FIXED_DAY_1": t["ZSTG1"].fillna("0").astype(str).str.strip(),
                "ADD_MONTHS_1": t["ZSMN1"].fillna("0").astype(str).str.strip(),
                "COMPANY_CODE": config.company_code.strip().upper(),
            }
        ).reset_index(drop=True)
    else:
        dp_payment_terms = pd.DataFrame(
            columns=[
                "PAYMENT_TERMS", "DAY_LIMIT", "BASELINE_RULE", "FIXED_DAY", "ADD_MONTHS",
                "DAYS_1", "DAYS_2", "DAYS_3", "FIXED_DAY_1", "ADD_MONTHS_1", "COMPANY_CODE",
            ]
        )

    return FiBankResult(
        dp_invoice=dp_invoice,
        dp_events=dp_events,
        dp_credits=dp_credits,
        dp_bank_actuals=dp_bank_actuals,
        dp_customer_terms=dp_customer_terms,
        dp_payment_terms=dp_payment_terms,
        controls=controls,
        split_summary=split_summary,
        raw_invoices=invoices,
        raw_events=events,
        bkpf_headers=raw.headers,
    )
