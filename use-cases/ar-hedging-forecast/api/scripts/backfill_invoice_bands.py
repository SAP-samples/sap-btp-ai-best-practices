"""Fill the invoice postings range (``INV_*`` columns) of the stored forecast runs, without new AI calls.

The invoice postings range (docs/invoice-posting-uncertainty.md) is new: the stored runs have no invoice
deviation, so the range of the current cycle cannot be calibrated on past errors. This script, per cycle
(oldest first):

1. takes the run the calibration would use (latest complete run of the cycle, ``select_calibration_runs``);
2. replays the cycle with SAP-RPT-1 in offline mode: every answer must come from ``ARCF_RPT_CACHE``, no
   AI Core call is made. A cycle with a missing answer is skipped;
3. checks that the replay gives the stored cash forecast, cash deviation and invoice postings to the cent.
   A cycle that does not match is skipped: the invoice deviation must belong to the stored forecast;
4. calibrates the invoice range of the cycle on the earlier cycles (out of sample, as the app does) and
   reports how many closed months fell inside P10-P90.

By default nothing is written: every read is a plain SELECT (no schema changes). ``--apply`` adds the
columns if needed and fills ``INV_*`` of the existing lines of the matched runs (no new run, no draft change,
cash columns untouched).

Examples (repository root):
    PYTHONPATH=api .venv/bin/python api/scripts/backfill_invoice_bands.py --company-code <CODE>
    PYTHONPATH=api .venv/bin/python api/scripts/backfill_invoice_bands.py --company-code <CODE> --cycles 2026-09 2026-10
    PYTHONPATH=api .venv/bin/python api/scripts/backfill_invoice_bands.py --company-code <CODE> --apply
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import text
from tqdm import tqdm

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.db.actuals import posted_invoices  # noqa: E402
from app.db.connection import get_engine, row_to_dict  # noqa: E402
from app.db.schema import ensure_hana_ready  # noqa: E402
from app.forecasting.calibration import build_invoice_past_frame, closed_months, select_calibration_runs  # noqa: E402
from app.forecasting.config import load_forecast_config  # noqa: E402
from app.forecasting.cutoffs import resolve_cutoffs  # noqa: E402
from app.forecasting.cycle import compute_cycle  # noqa: E402
from app.forecasting.engine import calendar_cutoffs, load_inputs  # noqa: E402
from app.forecasting.hana_sources import fetch_data_until, fetch_dp_bank_actuals_monthly, fetch_dp_cycle_calendar  # noqa: E402
from app.forecasting.invoice_bands import calibrate_invoice_lines, invoice_line_fields  # noqa: E402
from app.forecasting.rpt_client import RPTOfflineMissError, SAPRPTClient  # noqa: E402
from app.fx import FxRateBook  # noqa: E402
from app.integrations.local_bindings import load_local_bindings  # noqa: E402

TOLERANCE = 0.02  # cents of rounding allowed between the replay and the stored line
Key = Tuple[int, str]


@dataclass
class CycleReplay:
    """Outcome of the replay of one stored run.

    Attributes:
        cycle: origin cycle.
        run_id: stored run.
        status: MATCH, MISMATCH, CACHE_MISS or ERROR.
        max_diff: largest absolute difference between replay and stored values (MATCH / MISMATCH).
        detail: plain message for the report.
        invoice: (horizon, currency) -> (INV_IND_SD, INV_SHARES) of the replay.
    """

    cycle: str
    run_id: str
    status: str
    max_diff: Optional[float] = None
    detail: str = ""
    invoice: Dict[Key, Tuple[Optional[float], Dict[str, float]]] = field(default_factory=dict)


def read_rows(sql: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Plain SELECT with lower-case column names (no schema check, so a dry run writes nothing)."""
    with get_engine().connect() as conn:
        return [row_to_dict(r) for r in conn.execute(text(sql), params).mappings().all()]


def read_company(company_code: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(currencies of the forecast, hedged currencies) of a company code, as ``CompanyConfig`` builds them."""
    row = read_rows('SELECT * FROM "ARCF_COMPANY_CONFIG" WHERE "COMPANY_CODE" = :co', {"co": company_code})[0]
    hedged = tuple(sorted({c.strip().upper() for c in str(row["hedged_currencies"]).split(",") if c.strip()}))
    return tuple(sorted({*hedged, str(row["local_currency"]).strip().upper()})), hedged


def replay_run(run: Dict[str, Any], stored: List[Dict[str, Any]], ctx: Dict[str, Any]) -> CycleReplay:
    """Replay one stored run offline and compare it with its stored lines.

    Args:
        run: row of ``ARCF_FORECAST_RUNS``.
        stored: its lines.
        ctx: shared inputs (config, inputs, calendar, client, fx book, currencies, hedged).

    Returns:
        The replay outcome.
    """
    cycle = str(run["origin_cycle"])
    out = CycleReplay(cycle=cycle, run_id=str(run["run_id"]), status="ERROR")
    cfg = ctx["config"]
    plan = resolve_cutoffs(ctx["calendar"], cycle, str(run["cutoff_date"])[:10], cfg.first_cut_month)

    def regress(context: pd.DataFrame, query: pd.DataFrame, features, target: str) -> pd.DataFrame:
        return ctx["client"].regress_frame(context, query, features, target, batch_rows=cfg.batch_rows, use_cache=True)

    try:
        result = compute_cycle(
            ctx["inputs"], plan, origin_cycle=cycle, variant=str(run["variant"]), config=cfg, rpt_regress_fn=regress,
            fx_rate=lambda ccy: float(ctx["fx_book"].rate(ccy, cycle).value), currencies=ctx["currencies"], hedged=ctx["hedged"],
            with_unlinked=bool(run["with_unlinked"]),
        )
    except RPTOfflineMissError as exc:
        out.status, out.detail = "CACHE_MISS", str(exc)
        return out
    except Exception as exc:  # noqa: BLE001 - reported, the other cycles go on
        out.detail = f"{type(exc).__name__}: {exc}"
        return out

    replay = {(int(r.H), str(r.CCY)): r for r in result.lines.itertuples(index=False)}
    diffs: List[float] = []
    missing = 0
    for ln in stored:
        r = replay.get((int(ln["horizon"]), str(ln["currency"])))
        if r is None:
            missing += 1
            continue
        diffs.append(abs(float(r.TOTAL_DC) - float(ln["ai_total_dc"])))
        if ln.get("ind_sd_dc") is not None:
            diffs.append(abs(float(r.IND_SD) - float(ln["ind_sd_dc"])))
        if ln.get("ai_invoices_dc") is not None and not pd.isna(r.INVOICES_DC):
            diffs.append(abs(float(r.INVOICES_DC) - float(ln["ai_invoices_dc"])))
        out.invoice[(int(r.H), str(r.CCY))] = (None if r.INV_IND_SD is None else float(r.INV_IND_SD), dict(r.INV_SHARES))
    out.max_diff = max(diffs) if diffs else None
    if missing or out.max_diff is None or out.max_diff > TOLERANCE:
        out.status = "MISMATCH"
        out.detail = f"max difference {out.max_diff}, {missing} stored lines without replay"
    else:
        out.status = "MATCH"
    return out


def main() -> int:
    """Replay, calibrate, report, and write with ``--apply``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company-code", required=True)
    parser.add_argument("--variant", default="PLAN_ORG")
    parser.add_argument("--cycles", nargs="*", default=None, help="Only these cycles (YYYY-MM); default all")
    parser.add_argument("--apply", action="store_true", help="Write the INV_* columns of the matched runs")
    args = parser.parse_args()
    load_dotenv(API_DIR / ".env")
    load_local_bindings()
    logging.basicConfig(level=logging.WARNING)
    co = args.company_code.strip().upper()

    cfg = load_forecast_config(use_rpt_cache=True, rpt_offline=True)
    calendar = fetch_dp_cycle_calendar(co)
    runs = read_rows('SELECT * FROM "ARCF_FORECAST_RUNS" WHERE "COMPANY_CODE" = :co', {"co": co})
    run_ids = set(select_calibration_runs(runs, variant=args.variant, cutoffs=calendar_cutoffs(calendar), origin_cycle="9999-12"))
    chosen = sorted((r for r in runs if r["run_id"] in run_ids), key=lambda r: str(r["origin_cycle"]))
    if args.cycles:
        chosen = [r for r in chosen if str(r["origin_cycle"]) in set(args.cycles)]
    currencies, hedged = read_company(co)
    ctx = {
        "config": cfg, "calendar": calendar, "inputs": load_inputs(co, cfg), "fx_book": FxRateBook.from_db(co),
        "client": SAPRPTClient(model_name=cfg.model_name, model_version=cfg.model_version, use_cache=True, offline=True),
        "currencies": currencies, "hedged": hedged,
    }
    stored_of = {
        r["run_id"]: read_rows('SELECT * FROM "ARCF_FORECAST_LINES" WHERE "RUN_ID" = :rid ORDER BY "HORIZON", "CURRENCY"', {"rid": r["run_id"]})
        for r in chosen
    }

    replays: List[CycleReplay] = []
    for run in tqdm(chosen, desc="Replaying cycles (RPT cache only)", unit="cycle"):
        replays.append(replay_run(run, stored_of[run["run_id"]], ctx))

    # Lines of the matched runs with their replayed invoice deviation: the past of the calibration.
    matched = [rp for rp in replays if rp.status == "MATCH"]
    lines_all: List[Dict[str, Any]] = []
    for rp in matched:
        for ln in stored_of[rp.run_id]:
            sd, shares = rp.invoice.get((int(ln["horizon"]), str(ln["currency"])), (None, {}))
            lines_all.append({**ln, "inv_ind_sd_dc": sd, "_shares": shares})
    bank = fetch_dp_bank_actuals_monthly(co)
    closed = closed_months(bank, fetch_data_until(co))
    posted = posted_invoices(co)
    past = build_invoice_past_frame(lines_all, posted, closed)

    updates: List[Dict[str, Any]] = []
    report: List[Dict[str, Any]] = []
    run_of = {r["run_id"]: r for r in chosen}
    for rp in matched:
        own = [ln for ln in lines_all if ln["run_id"] == rp.run_id]
        frame = pd.DataFrame(
            [{"H": int(ln["horizon"]), "TARGET_MONTH": ln["target_month"], "CCY": ln["currency"], "INVOICES_DC": ln.get("ai_invoices_dc"),
              "INV_IND_SD": ln["inv_ind_sd_dc"]} for ln in own]
        )
        bands = calibrate_invoice_lines(frame, past, origin_cycle=rp.cycle, method=str(run_of[rp.run_id]["band_method"]))
        for ln in own:
            key = (int(ln["horizon"]), str(ln["currency"]))
            fields = invoice_line_fields(ln.get("ai_invoices_dc"), ln["inv_ind_sd_dc"], ln["_shares"], bands.get(key))
            updates.append({"line_id": ln["line_id"], **fields})
            month = str(ln["target_month"])
            if fields["inv_p10_dc"] is not None and month in set(closed):
                actual = posted.get((month, str(ln["currency"])), 0.0)
                report.append({"cycle": rp.cycle, "h": key[0], "ccy": key[1], "inside": fields["inv_p10_dc"] <= actual <= fields["inv_p90_dc"]})

    print("\nReplay per cycle")
    for rp in replays:
        print(f"  {rp.cycle}  run {rp.run_id[:8]}  {rp.status:<10} max diff {rp.max_diff}  {rp.detail[:120]}")
    if report:
        cov = pd.DataFrame(report)
        print("\nClosed months inside the invoice P10-P90 range (target about 80 %)")
        for h, g in cov.groupby("h"):
            print(f"  horizon {h}: {int(g['inside'].sum())} / {len(g)} ({100.0 * g['inside'].mean():.0f} %)")
        print(f"  all: {int(cov['inside'].sum())} / {len(cov)} ({100.0 * cov['inside'].mean():.0f} %)")
    print(f"\n{len(updates)} lines of {len(matched)} matched runs would be filled.")

    if not args.apply:
        print("Dry run: nothing written. Add --apply to write.")
        return 0
    ensure_hana_ready()
    columns = [k for k in updates[0] if k != "line_id"] if updates else []
    sets = ", ".join(f'"{c.upper()}" = :{c}' for c in columns)
    with get_engine().begin() as conn:
        for u in tqdm(updates, desc="Writing INV_* columns", unit="line"):
            conn.execute(text(f'UPDATE "ARCF_FORECAST_LINES" SET {sets} WHERE "LINE_ID" = :line_id'), u)
    print(f"Written: {len(updates)} lines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
