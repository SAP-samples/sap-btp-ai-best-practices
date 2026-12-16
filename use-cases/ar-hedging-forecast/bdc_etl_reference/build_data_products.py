"""Complete standalone SAP BDC reference ETL: raw ECC extracts -> 12 ``ARCF_DP_*`` + ``ARCF_FX_RATE_MONTHLY`` (13 contract tables).

Starting from an empty SAP HANA Cloud schema (or SQLite database) and raw ERP CSV/BW extract
files on disk, this script builds and loads every canonical Data Product table required by the
``api/`` multi-horizon SAP-RPT-1.6 forecasting engine:

1. ``fi`` step (FI/AR + Bank Statements):
   * ``ARCF_DP_INVOICE`` (third-party ``BSID``/``BSAD`` + ``BKPF`` + ``KNA1``, residual chains, net due)
   * ``ARCF_DP_PAYMENT_EVENT`` (``DIRECT`` / ``INDIRECT`` / multi-hop ``CHAIN`` bank links,
     ``AUTO_CLEARING``, ``split_untraced_cash`` -> ``CLEARING_REST`` / ``NONCASH``, ``CENSOR``, ``REVERSED``)
   * ``ARCF_DP_CREDIT_ALLOCATION`` (``REFERENCE`` + ``CLEARING_GROUP`` backward-walk credit allocation)
   * ``ARCF_DP_BANK_ACTUALS_MONTHLY`` (``FEBKO`` + ``FEBEP`` customer collections)
   * ``ARCF_DP_CUSTOMER_TERMS`` (``KNB1``)
   * ``ARCF_DP_PAYMENT_TERMS`` (``T052``)
   * ``ARCF_DP_CYCLE_CALENDAR`` (from ``--calendar-csv`` or auto-generated monthly cut-offs)
   * Runs the FI/Bank reconciliation controls. A failed control stops the load before anything is written,
     unless ``--no-strict`` is given.
1b. ``customers`` step (display only, never a model input):
   * ``ARCF_DP_CUSTOMER_MASTER`` (``KNA1.NAME1`` of the customers ``KNB1`` lists for the company code).
     It can run alone: ``--steps customers``.
2. ``sd`` step (Sales Orders + CDPOS Point-in-Time Rollback + Billing Links):
   * Enriches ``ARCF_DP_INVOICE`` with ``SALES_ORG``, ``SOLD_TO``, ``DIST_CHANNEL``, ``DIVISION``
     (``BKPF.AWKEY -> VBRK``)
   * ``ARCF_DP_OPEN_ORDER_SNAPSHOT`` (point-in-time open orders as-of every cut-off in
     ``ARCF_DP_CYCLE_CALENDAR``, with ``CDHDR``/``CDPOS`` rollback, ``VBFA`` Layer-A billing
     subtraction, and ``LIKP`` delivered-not-invoiced detection)
   * ``ARCF_DP_INVOICE_ORDER_LINK`` (proportional ``VBRP(AUBEL, AUPOS)`` allocation)
3. ``plan`` step (Demand Plan):
   * ``ARCF_DP_DEMAND_PLAN`` (SAP BW Dynamic List Display ``.txt``/``.csv`` or canonical ``.csv``)
4. ``fx`` step (Exchange Rates):
   * ``ARCF_FX_RATE_MONTHLY`` (both ``SAP_RATE_TABLE`` from ``TCURR``/``TCURF``/``TCURV`` and
     ``DOCUMENT_RATE`` from ``BKPF.KURSF``)

Each load writes its steps into ``ARCF_DP_LOAD_LOG`` (``load_log.py``); the forecast does not run while a step is not
finished. The package is independent of the application (``api/``): it shares the contract file and the credentials.

In production, SAP BDC / Datasphere / Databricks owns these ETL transformations and publishes
``ARCF_DP_*`` + ``ARCF_FX_RATE_MONTHLY`` directly into HANA Cloud.

Usage (from repository root):
    PYTHONPATH=. python3 bdc_etl_reference/build_data_products.py \\
        --company-code <CC> \\
        --extract-dir /path/to/actuals \\
        --forecast-dir /path/to/forecast \\
        --order-types <TYPE1>,<TYPE2> \\
        --replace

    # Customer names only (fast; reads KNA1 and KNB1):
    PYTHONPATH=. python3 bdc_etl_reference/build_data_products.py \\
        --company-code <CC> --extract-dir /path/to/actuals --steps customers
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bdc_etl_reference.config import EtlConfig  # noqa: E402
from bdc_etl_reference.contract import table_specs  # noqa: E402
from bdc_etl_reference.database import env_file  # noqa: E402
from bdc_etl_reference.load_log import LoadLog  # noqa: E402
from bdc_etl_reference.steps import STEPS, LoadState  # noqa: E402

ALL_STEPS: tuple[str, ...] = tuple(STEPS)


def _parse_csv_tuple(raw: str) -> tuple[str, ...]:
    """Values of a comma-separated option."""
    return tuple(item.strip() for item in raw.split(",") if item.strip()) if raw else ()


def run_build_data_products(
    config: EtlConfig,
    *,
    extract_dir: Path,
    forecast_dir: Optional[Path] = None,
    fx_dir: Optional[Path] = None,
    calendar_csv: Optional[Path] = None,
    steps: Sequence[str] = ALL_STEPS,
    currencies: Optional[List[str]] = None,
    default_cutoff_day: int = 24,
    replace: bool = False,
) -> Dict[str, int]:
    """Run the selected steps (``fi``, ``customers``, ``sd``, ``plan``, ``fx``) in that order.

    Args:
        config: ETL configuration.
        extract_dir: folder of the raw extracts.
        forecast_dir: folder of the sales plans (default: ``forecast`` next to the extracts).
        fx_dir: folder of the rate tables (default: ``fx_rates`` inside the extracts, or the extracts).
        calendar_csv: file with the cut-offs.
        steps: steps to run.
        currencies: currencies of the exchange rates.
        default_cutoff_day: day of the generated cut-offs.
        replace: delete the rows of the company code before writing.

    Returns:
        Rows written per table.

    Raises:
        ValueError: unknown step.
        RuntimeError: a control failed (strict mode), or a step could not be loaded.
    """
    wanted = {s.strip().lower() for s in steps if s.strip()}
    unknown = wanted - set(ALL_STEPS)
    if unknown:
        raise ValueError(f"Unknown ETL steps: {sorted(unknown)}. Valid steps: {', '.join(ALL_STEPS)}")
    ordered = [s for s in ALL_STEPS if s in wanted]
    extract_path = Path(extract_dir)
    if forecast_dir is None and (extract_path.parent / "forecast").exists():
        forecast_dir = extract_path.parent / "forecast"
    if fx_dir is None:
        fx_dir = extract_path / "fx_rates" if (extract_path / "fx_rates").exists() else extract_path

    log = LoadLog(config.company_code.strip().upper(), ordered)
    state = LoadState(
        config=config, extract_dir=extract_path, forecast_dir=forecast_dir, fx_dir=Path(fx_dir), calendar_csv=calendar_csv, replace=replace,
        default_cutoff_day=default_cutoff_day, currencies=currencies, with_orders="sd" in wanted, log=log,
    )
    for step in ordered:
        before = dict(state.counts)
        try:
            log.begin(step)
            result = STEPS[step](state)
            log.complete(step, state.rows_since(before), result["data_until"], result.get("controls"))
        except BaseException:
            log.fail(step)
            raise
    return state.counts


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line; returns the exit code (1 when the load failed)."""
    parser = argparse.ArgumentParser(
        description="Build all 13 contract tables (10 core modeling ARCF_DP_* tables, ARCF_DP_CUSTOMER_MASTER, ARCF_DP_LOAD_LOG, and ARCF_FX_RATE_MONTHLY) from raw ERP extracts."
    )
    parser.add_argument("--company-code", default=os.getenv("COMPANY_CODE", ""), help="SAP Company Code (BUKRS)")
    parser.add_argument("--extract-dir", type=Path, required=True, help="Directory with raw SAP actuals CSV folders")
    parser.add_argument("--forecast-dir", type=Path, default=None, help="Directory with demand plan exports (.csv/.txt)")
    parser.add_argument("--fx-dir", type=Path, default=None, help="Directory with TCURR/TCURF/TCURV (default: <extract-dir>/fx_rates or <extract-dir>)")
    parser.add_argument("--calendar-csv", type=Path, default=None, help="Optional CSV defining ORIGIN_CYCLE, CUTOFF_DATE, DOWNLOAD_DATE, CUTOFF_MODE")
    parser.add_argument("--steps", default="fi,customers,sd,plan,fx", help="Comma-separated stages to run (subset of: fi,customers,sd,plan,fx)")
    parser.add_argument("--period-start", default="2024-10-01", help="Modelling window start date (YYYY-MM-DD)")
    parser.add_argument("--local-ccy", default="EUR", help="Company local currency (default: EUR)")
    parser.add_argument("--cutoff-mode", choices=("cut", "eom"), default="cut", help="Default cut-off mode when auto-generating calendar")
    parser.add_argument("--cutoff-day", type=int, default=24, help="Default day of month for cut mode calendar generation")
    parser.add_argument("--as-of-lag-days", type=int, default=5, help="Observation lag in days for EOM mode (default: 5)")
    parser.add_argument("--chain-max-hops", type=int, default=5, help="Max reposting hops for bank & credit chains (default: 5)")
    parser.add_argument("--residual-posting-keys", default="06,04", help="Comma-separated BSCHL residual posting keys (default: 06,04)")
    parser.add_argument("--auto-clearing-users", default="", help="Comma-separated BKPF.USNAM values for automatic cash-application runs")
    parser.add_argument("--order-types", default="", help="Comma-separated eligible SD VBAK.AUART order types (required for step sd)")
    parser.add_argument("--plan-providers", default="", help="Optional comma-separated SAP BW InfoProvider filter for demand plans")
    parser.add_argument("--plan-key-prefix", default="", help="Optional source-system key prefix to strip in demand plan keys (e.g. 'S4_')")
    parser.add_argument("--plan-version", default="", help="Optional demand plan version filter (blank = keep all versions)")
    parser.add_argument("--currencies", default="", help="Comma-separated FX currencies (blank = auto-detect from invoices / TCURR)")
    parser.add_argument("--base-rate-type", default="M", help="SAP FX base rate type (default: M)")
    parser.add_argument("--fx-start", default="2024-01", help="First YYYY-MM month to resolve FX rates from")
    parser.add_argument("--chunk-rows", type=int, default=5000, help="Rows per DB insert batch (default: 5000)")
    parser.add_argument("--no-strict", action="store_true", help="Load even if an FI/Bank data control fails")
    parser.add_argument("--replace", action="store_true", help="Replace existing rows for --company-code before inserting")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    args = parser.parse_args(argv)

    load_dotenv(env_file())
    if not args.company_code:
        parser.error("--company-code is required (or set COMPANY_CODE in the environment)")

    cfg = EtlConfig(
        company_code=args.company_code.strip().upper(),
        period_start=args.period_start,
        local_ccy=args.local_ccy.strip().upper(),
        as_of_lag_days=args.as_of_lag_days,
        cutoff_mode=args.cutoff_mode,
        chain_max_hops=args.chain_max_hops,
        residual_posting_keys=_parse_csv_tuple(args.residual_posting_keys) or ("06", "04"),
        auto_clearing_users=_parse_csv_tuple(args.auto_clearing_users),
        order_types=_parse_csv_tuple(args.order_types),
        demand_plan_providers=_parse_csv_tuple(args.plan_providers),
        demand_plan_key_prefix=args.plan_key_prefix,
        demand_plan_version=args.plan_version,
        base_rate_type=args.base_rate_type,
        fx_start=args.fx_start,
        insert_chunk_rows=args.chunk_rows,
        strict=not args.no_strict,
        progress=not args.no_progress,
    )

    steps = list(_parse_csv_tuple(args.steps))
    if "sd" in steps and not cfg.order_types:
        parser.error("--order-types is required for step sd")
    ccys = [c.upper() for c in _parse_csv_tuple(args.currencies)] if args.currencies else None
    t_all = time.monotonic()

    try:
        counts = run_build_data_products(
            cfg,
            extract_dir=args.extract_dir,
            forecast_dir=args.forecast_dir,
            fx_dir=args.fx_dir,
            calendar_csv=args.calendar_csv,
            steps=steps,
            currencies=ccys,
            default_cutoff_day=args.cutoff_day,
            replace=args.replace,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\n=== Completed BDC Data Product Build ({cfg.company_code}) in {time.monotonic() - t_all:.1f}s ===")
    for tbl in table_specs():
        if tbl in counts:
            print(f"  {tbl:<32s} {counts[tbl]:>10,d} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
