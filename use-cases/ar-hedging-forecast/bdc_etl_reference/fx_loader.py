"""Reference SAP exchange-rate loader (``TCURR``/``TCURF``/``TCURV`` + ``BKPF.KURSF`` -> ``ARCF_FX_RATE_MONTHLY``).

In production, SAP BDC / Datasphere publishes ``ARCF_FX_RATE_MONTHLY`` directly using these rules.
Populates both:
* ``SOURCE = 'SAP_RATE_TABLE'`` from ``TCURR``, ``TCURF``, and ``TCURV`` via ``fx_resolver.monthly_rates``.
* ``SOURCE = 'DOCUMENT_RATE'`` from ``BKPF.KURSF`` via ``fx_resolver.monthly_document_rates``.

Usage (from repository root):
    PYTHONPATH=. python3 bdc_etl_reference/fx_loader.py \\
        --company-code <CC> --data-dir /path/to/actuals --replace
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bdc_etl_reference.csv_io import (  # noqa: E402
    find_table_file,
    log_step,
    parse_sap_date,
    read_sap_csv,
    read_sap_table_filtered,
)
from bdc_etl_reference.database import ensure_tables, env_file, get_engine  # noqa: E402
from bdc_etl_reference.fx_rates import (  # noqa: E402
    RAW_COLUMNS,
    SOURCE_DOCUMENT_RATE,
    SOURCE_RATE_TABLE,
    new_batch_id,
    prepare_raw_frame,
    raw_table_columns,
    write_monthly_rates,
)
from bdc_etl_reference.fx_resolver import monthly_document_rates, monthly_rates  # noqa: E402
from bdc_etl_reference.row_filters import none_of  # noqa: E402

logger = logging.getLogger("bdc_fx_loader")


def find_fx_extract_file(data_dir: Path, sap_table: str, extra_dirs: Iterable[Path] = ()) -> Optional[Path]:
    """Search ``data_dir``, ``data_dir/fx_rates``, and ``extra_dirs`` for ``TCURR``/``TCURF``/``TCURV``."""
    search_roots = [Path(data_dir), Path(data_dir) / "fx_rates", *[Path(d) for d in extra_dirs]]
    for root in search_roots:
        if not root.exists():
            continue
        hit = find_table_file(root, sap_table)
        if hit is not None:
            return hit
    return None


def _compute_document_rates_from_frame(
    bkpf: pd.DataFrame,
    *,
    local_ccy: str,
    currencies: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute monthly modal document rates (``BKPF.KURSF``) from an in-memory ``BKPF`` frame."""
    if bkpf.empty or not {"WAERS", "BUDAT", "KURSF"} <= set(bkpf.columns):
        return pd.DataFrame()
    loc = local_ccy.strip().upper()
    waers = bkpf["WAERS"].fillna("").astype(str).str.strip().str.upper()
    mask = (waers != "") & (waers != loc)
    if currencies:
        wanted = {c.strip().upper() for c in currencies}
        mask = mask & waers.isin(wanted)
    sub = bkpf[mask]
    if sub.empty:
        return pd.DataFrame()
    sub_waers = waers[mask]
    dt = parse_sap_date(sub["BUDAT"])
    kursf = pd.to_numeric(sub["KURSF"], errors="coerce")
    valid = dt.notna() & kursf.notna() & (kursf != 0.0)
    if not valid.any():
        return pd.DataFrame()
    grp = (
        pd.DataFrame(
            {
                "CCY": sub_waers[valid].to_numpy(),
                "MONTH": dt[valid].dt.strftime("%Y-%m").to_numpy(),
                "KURSF": kursf[valid].to_numpy(dtype=float),
            }
        )
        .groupby(["CCY", "MONTH", "KURSF"], as_index=False)
        .size()
        .rename(columns={"size": "N_DOCS"})
    )
    grp["LOCAL_CCY"] = loc
    resolved = monthly_document_rates(grp)
    if resolved.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "CCY": resolved["CCY"],
            "LOCAL_CCY": resolved["LOCAL_CCY"],
            "MONTH": resolved["MONTH"],
            "BASE_RATE_TYPE": None,
            "EFFECTIVE_RATE_TYPE": None,
            "LOCAL_PER_UNIT": resolved["LOCAL_PER_UNIT"],
            "VALID_FROM": None,
            "METHOD": "DOCUMENT_MODE",
            "N_OBS": resolved["N_DOCS"].astype(int),
        }
    )


def _compute_document_rates_from_bkpf(
    bkpf_root: Path,
    *,
    company_code: str,
    local_ccy: str,
    currencies: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load ``BKPF`` (DuckDB-accelerated) and compute monthly modal document rates."""
    loc = local_ccy.strip().upper()
    bkpf = read_sap_table_filtered(
        bkpf_root,
        "BKPF",
        usecols={"BUKRS", "WAERS", "BUDAT", "KURSF"},
        company_code=company_code,
        where=(none_of("WAERS", loc), none_of("KURSF", "")),
        as_none=False,
    )
    return _compute_document_rates_from_frame(bkpf, local_ccy=loc, currencies=currencies)


def load_fx_rates_to_hana(
    *,
    company_code: str,
    fx_dir: Path,
    extract_dir: Optional[Path] = None,
    currencies: Optional[List[str]] = None,
    local_ccy: str = "EUR",
    base_rate_type: str = "M",
    start: str = "2024-01",
    end: Optional[str] = None,
    bkpf_headers: Optional[pd.DataFrame] = None,
    conn=None,
    progress: bool = True,
) -> Dict[str, int]:
    """Resolve ``SAP_RATE_TABLE`` (TCURR/TCURF/TCURV) and ``DOCUMENT_RATE`` (BKPF.KURSF) into ``ARCF_FX_RATE_MONTHLY``."""
    co = company_code.strip().upper()
    loc = local_ccy.strip().upper()
    batch_id = new_batch_id()
    extra_dirs = [extract_dir] if extract_dir is not None else []

    frames: Dict[str, pd.DataFrame] = {}
    table_iter = tqdm(list(RAW_COLUMNS), desc="Reading FX extracts", unit="table") if progress else list(RAW_COLUMNS)
    for sap_table in table_iter:
        fp = find_fx_extract_file(fx_dir, sap_table, extra_dirs=extra_dirs)
        if fp is None:
            frames[sap_table] = pd.DataFrame(columns=raw_table_columns(sap_table))
            continue
        raw = read_sap_csv(fp)
        frames[sap_table] = prepare_raw_frame(sap_table, raw, batch_id)

    tcurf = frames["TCURF"].copy()
    tcurr = frames["TCURR"].copy()
    tcurv = frames["TCURV"].copy()
    for frame in (tcurf, tcurr):
        frame["EFFECTIVE_DATE"] = pd.to_datetime(frame["EFFECTIVE_DATE"], errors="coerce")
        for col in ("FFACT", "TFACT", "UKURS"):
            if col in frame.columns:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if not tcurf.empty:
        tcurf["ABWGA_DATE"] = pd.to_datetime(
            tcurf["ABWGA"].where(~tcurf["ABWGA"].isin(["", "00000000"])),
            format="%Y%m%d",
            errors="coerce",
        )
    else:
        tcurf["ABWGA_DATE"] = pd.NaT
    tcurr = tcurr.dropna(subset=["EFFECTIVE_DATE", "UKURS"])
    inversion = {str(r["KURST"]): str(r.get("XINVR") or "").strip() == "X" for r in tcurv.to_dict("records")}

    # Determine target currencies (explicit list, or discovered from TCURR)
    target_ccys = [c.strip().upper() for c in (currencies or []) if c.strip() and c.strip().upper() != loc]
    if not target_ccys and not tcurr.empty:
        ccy_set = (
            set(tcurr.loc[tcurr["TCURR"] == loc, "FCURR"].dropna().astype(str).str.strip().str.upper())
            | set(tcurr.loc[tcurr["FCURR"] == loc, "TCURR"].dropna().astype(str).str.strip().str.upper())
        )
        ccy_set.discard(loc)
        ccy_set.discard("")
        target_ccys = sorted(ccy_set)

    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today()
    rate_table_monthly = pd.DataFrame()
    if not tcurr.empty and target_ccys:
        parts = [
            monthly_rates(
                tcurf,
                tcurr,
                inversion,
                base_rate_type,
                [ccy],
                loc,
                pd.Timestamp(f"{start}-01"),
                end_ts,
            )
            for ccy in sorted(target_ccys)
        ]
        if parts:
            rate_table_monthly = pd.concat(parts, ignore_index=True).rename(columns={"N_DAYS": "N_OBS"})
            rate_table_monthly = rate_table_monthly.dropna(subset=["LOCAL_PER_UNIT"]).reset_index(drop=True)

    # Compute DOCUMENT_RATE from in-memory BKPF (zero re-scan) or BKPF.csv when run standalone
    if bkpf_headers is not None and not bkpf_headers.empty and {"WAERS", "BUDAT", "KURSF"} <= set(bkpf_headers.columns):
        doc_monthly = _compute_document_rates_from_frame(
            bkpf_headers,
            local_ccy=loc,
            currencies=target_ccys or None,
        )
    else:
        bkpf_root = extract_dir if extract_dir is not None else fx_dir
        doc_monthly = (
            _compute_document_rates_from_bkpf(
                bkpf_root,
                company_code=co,
                local_ccy=loc,
                currencies=target_ccys or None,
            )
            if find_table_file(bkpf_root, "BKPF") is not None
            else pd.DataFrame()
        )
    if progress:
        log_step(
            f"  resolved FX rates: SAP_RATE_TABLE={len(rate_table_monthly):,}, "
            f"DOCUMENT_RATE={len(doc_monthly):,} currency-months"
        )

    written = {SOURCE_RATE_TABLE: 0, SOURCE_DOCUMENT_RATE: 0}

    def _write(active_conn) -> None:
        if not rate_table_monthly.empty:
            written[SOURCE_RATE_TABLE] = write_monthly_rates(
                active_conn, co, SOURCE_RATE_TABLE, rate_table_monthly, batch_id
            )
        if not doc_monthly.empty:
            written[SOURCE_DOCUMENT_RATE] = write_monthly_rates(
                active_conn, co, SOURCE_DOCUMENT_RATE, doc_monthly, batch_id
            )

    if conn is not None:
        _write(conn)
    else:
        engine = get_engine()
        with engine.begin() as active_conn:
            ensure_tables(active_conn)
            _write(active_conn)
    return written


def load_rate_extract_and_resolve(
    *,
    company_code: str,
    data_dir: Path,
    currencies: List[str],
    local_ccy: str = "EUR",
    base_rate_type: str = "M",
    start: str = "2024-01",
    replace: bool = False,
) -> int:
    """Backwards-compatible helper returning total FX rows written."""
    res = load_fx_rates_to_hana(
        company_code=company_code,
        fx_dir=data_dir,
        extract_dir=data_dir,
        currencies=currencies,
        local_ccy=local_ccy,
        base_rate_type=base_rate_type,
        start=start,
    )
    return sum(res.values())


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve SAP FX rate tables + BKPF.KURSF into ARCF_FX_RATE_MONTHLY.")
    parser.add_argument("--company-code", default=os.getenv("COMPANY_CODE", ""), required=False)
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with TCURR/TCURF/TCURV (and optional BKPF)")
    parser.add_argument("--currencies", default="", help="Comma-separated currencies (blank = auto-detect)")
    parser.add_argument("--local-ccy", default="EUR")
    parser.add_argument("--base-rate-type", default="M")
    parser.add_argument("--start", default="2024-01")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    load_dotenv(env_file())
    if not args.company_code:
        parser.error("--company-code is required (or set COMPANY_CODE)")

    ccys = [c.strip().upper() for c in args.currencies.split(",") if c.strip()] if args.currencies else None
    res = load_fx_rates_to_hana(
        company_code=args.company_code,
        fx_dir=args.data_dir,
        extract_dir=args.data_dir,
        currencies=ccys,
        local_ccy=args.local_ccy,
        base_rate_type=args.base_rate_type,
        start=args.start,
    )
    print(
        f"Wrote ARCF_FX_RATE_MONTHLY for {args.company_code.upper()}: "
        f"SAP_RATE_TABLE={res[SOURCE_RATE_TABLE]}, DOCUMENT_RATE={res[SOURCE_DOCUMENT_RATE]}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
