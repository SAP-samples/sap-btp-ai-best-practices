"""Run one forecast cycle: read the tables, compute, calibrate the ranges and store the result.

* ``run_forecast_cycle`` computes the whole forecast with SAP-RPT-1 (``cycle.compute_cycle``) and stores an
  immutable run. It is called from the command line (``python -m app.forecasting.run_cycle``) and from the
  screen (``start_full_pipeline_async``, tracked in ``ARCF_RECALC_JOBS``).
* ``recalibrate.run_recalibrate`` only recomputes the ranges of a stored run.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from ..db import repository as repo
from ..db.company_config import get_company_config
from ..db.schema import ensure_hana_ready
from ..fx import FxRateBook
from .calibration import RUN_TYPE_FULL, build_past_frame, calibrate_cycle, select_calibration_runs
from .config import ForecastConfig, load_forecast_config
from .cutoffs import resolve_cutoffs
from .cycle import CycleInputs, CycleResult, compute_cycle
from .invoice_bands import calibrate_invoice_lines, invoice_line_fields, past_invoice_forecasts
from .hana_sources import (
    check_dp_readiness,
    fetch_data_until,
    fetch_dp_bank_actuals_monthly,
    fetch_dp_credit_allocations,
    fetch_dp_customer_terms,
    fetch_dp_cycle_calendar,
    fetch_dp_demand_plan,
    fetch_dp_invoice_order_links,
    fetch_dp_invoices,
    fetch_dp_open_order_snapshots,
    fetch_dp_payment_events,
    fetch_dp_payment_terms,
    fetch_load_log,
)
from .preflight import check_inputs, check_load
from .rpt_client import SAPRPTClient
from .uncertainty import CALIBRATION_METHODS, derive_confidence

logger = logging.getLogger(__name__)

VALID_VARIANTS = ("PLAN_ORG", "C0")
Bands = Dict[Tuple[int, str], Dict[str, Any]]


def calendar_cutoffs(calendar: pd.DataFrame) -> Dict[str, str]:
    """Cut-off date per cycle of the calendar, as text.

    Args:
        calendar: ``ARCF_DP_CYCLE_CALENDAR`` rows.

    Returns:
        {cycle ``YYYY-MM``: date ``YYYY-MM-DD``}.
    """
    return {
        str(r.ORIGIN_CYCLE)[:7]: pd.Timestamp(r.CUTOFF_DATE).strftime("%Y-%m-%d")
        for r in calendar.itertuples(index=False)
        if pd.notna(r.CUTOFF_DATE)
    }


def past_forecasts(
    company_code: str, *, variant: str, origin_cycle: str, calendar: pd.DataFrame, bank_actuals: pd.DataFrame, with_unlinked: bool
) -> Tuple[pd.DataFrame, List[str]]:
    """Past forecasts and real receipts that calibrate the ranges of a cycle.

    Args:
        company_code: company code.
        variant: variant of the current forecast.
        origin_cycle: current cycle.
        calendar: cycle calendar.
        bank_actuals: monthly bank receipts.
        with_unlinked: whether the current forecast includes the unlinked receipts.

    Returns:
        (frame of ``calibration.build_past_frame``, warnings).
    """
    run_ids = select_calibration_runs(
        repo.list_company_runs(company_code), variant=variant, cutoffs=calendar_cutoffs(calendar), origin_cycle=origin_cycle
    )
    return build_past_frame(
        repo.get_lines_of_runs(run_ids), repo.get_segment_bands(run_ids), bank_actuals, with_unlinked=with_unlinked,
        data_until=fetch_data_until(company_code),
    )


def band_fields(band: Dict[str, Any]) -> Dict[str, Any]:
    """Columns of ``ARCF_FORECAST_LINES`` that hold a calibrated range.

    Args:
        band: row of ``calibration.calibrate_cycle``.

    Returns:
        Column values.
    """
    return {
        "p10_dc": float(band["P10"]),
        "p33_dc": float(band["P33"]),
        "p50_dc": float(band["P50"]),
        "p90_dc": float(band["P90"]),
        "half_width_80_dc": float(band["HALF_WIDTH_80"]),
        "band_k_source": str(band["K_SOURCE"]),
        "band_k_factor": float(band["K_FACTOR"]),
        "band_n_past_exact": int(band["N_PAST_EXACT"]),
        "band_n_past_donor": int(band["N_PAST_DONOR"]),
        "band_n_past_obs": int(band["N_PAST_OBS"]),
    }


def segment_record(target_month: str, horizon: int, segment: str, ind_sd: float, share_var_u: float, band: Dict[str, Any]) -> Dict[str, Any]:
    """Row of ``ARCF_FORECAST_SEGMENT_BANDS``.

    Args:
        target_month: cash month.
        horizon: months ahead.
        segment: total.
        ind_sd: deviation before calibration, in EUR.
        share_var_u: part of the variance that comes from the unlinked receipts.
        band: row of ``calibration.calibrate_cycle``.

    Returns:
        Record for ``repository.save_new_forecast_run``.
    """
    return {
        "target_month": target_month, "horizon": int(horizon), "segment": segment, "forecast_eur": float(band["P50"]),
        "ind_sd_eur": float(ind_sd), "p10_eur": float(band["P10"]), "p33_eur": float(band["P33"]), "p50_eur": float(band["P50"]),
        "p90_eur": float(band["P90"]), "half_width_80_eur": float(band["HALF_WIDTH_80"]), "k_source": str(band["K_SOURCE"]),
        "k_factor": float(band["K_FACTOR"]), "n_past_exact": int(band["N_PAST_EXACT"]), "n_past_obs": int(band["N_PAST_OBS"]),
        "share_var_u": round(float(share_var_u), 4),
    }


def load_inputs(company_code: str, config: ForecastConfig) -> CycleInputs:
    """Read the tables of a company code.

    Args:
        company_code: company code.
        config: forecasting configuration.

    Returns:
        The tables.
    """
    return CycleInputs(
        roots=fetch_dp_invoices(company_code),
        events=fetch_dp_payment_events(company_code),
        credits=fetch_dp_credit_allocations(company_code),
        open_snapshots=fetch_dp_open_order_snapshots(company_code),
        invoice_order_links=fetch_dp_invoice_order_links(company_code),
        demand_plan=fetch_dp_demand_plan(company_code, version=config.demand_plan_version),
        bank_actuals=fetch_dp_bank_actuals_monthly(company_code),
        customer_terms=fetch_dp_customer_terms(company_code),
        payment_terms=fetch_dp_payment_terms(company_code),
    )


def build_line_records(
    result: CycleResult, bands: Bands, *, business_group: str, hedged: Sequence[str], invoice_bands: Optional[Bands] = None
) -> List[Dict[str, Any]]:
    """Rows of ``ARCF_FORECAST_LINES`` of a computed cycle.

    Args:
        result: computed cycle.
        bands: calibrated cash ranges.
        invoice_bands: calibrated invoice postings ranges (``invoice_bands.calibrate_invoice_lines``);
            lines without one keep empty ``INV_*`` columns.
        business_group: business group of the run.
        hedged: hedged currencies.

    Returns:
        Records for ``repository.save_new_forecast_run``.
    """
    records = []
    inv_bands = invoice_bands or {}
    for r in result.lines.itertuples(index=False):
        band = bands[(int(r.H), r.CCY)]
        invoices = None if pd.isna(r.INVOICES_DC) else round(float(r.INVOICES_DC), 2)
        inv_sd = getattr(r, "INV_IND_SD", None)
        inv_fields = invoice_line_fields(
            invoices, None if inv_sd is None or pd.isna(inv_sd) else float(inv_sd), getattr(r, "INV_SHARES", {}) or {},
            inv_bands.get((int(r.H), r.CCY)),
        )
        tier, reason = derive_confidence(r.TOTAL_DC, float(band["HALF_WIDTH_80"]), result.layer_c.plan_role, int(r.H))
        records.append(
            {
                "target_month": r.TARGET_MONTH, "horizon": int(r.H), "bg": business_group, "currency": r.CCY,
                "is_hedged_fx": r.CCY in set(hedged), "ai_open_invoices": r.A_DC, "ai_open_orders": r.B_DC,
                "ai_sales_plan": r.C_DC, "ai_unlinked_cash": r.U_DC, "ai_total_dc": r.TOTAL_DC, "ai_total_eur": r.TOTAL_EUR,
                "fx_rate_to_eur": r.FX, "ind_sd_dc": r.IND_SD, "confidence_tier": tier, "confidence_reason": reason,
                "ai_invoices_dc": invoices,
                **band_fields(band), **r.SHARES, **inv_fields,
            }
        )
    return records


def run_forecast_cycle(
    *,
    origin_cycle: str,
    company_code: str,
    variant: str = "PLAN_ORG",
    band_method: str = "rms_student_t",
    with_unlinked: bool = True,
    cutoff_date: Optional[str] = None,
    use_rpt_cache: bool = True,
    actor_user: str = "system",
    actor_role: str = "hedge_manager",
    config: Optional[ForecastConfig] = None,
    rpt_client: Optional[SAPRPTClient] = None,
    progress_cb: Optional[Callable[[str, int], None]] = None,
    allow_c0: bool = False,
) -> Dict[str, Any]:
    """Compute and store the forecast of one cycle.

    Args:
        origin_cycle: cycle month ``YYYY-MM``.
        company_code: company code.
        variant: ``PLAN_ORG`` or ``C0``.
        band_method: calibration method of the ranges.
        with_unlinked: add the unlinked bank receipts.
        cutoff_date: explicit cut-off day instead of the calendar's.
        use_rpt_cache: reuse stored SAP-RPT-1 answers.
        actor_user: display name for the audit trail.
        actor_role: role for the audit trail.
        config: forecasting configuration.
        rpt_client: SAP-RPT-1 client (tests).
        progress_cb: called with a message and a percentage.
        allow_c0: without a sales plan, use the recent average and store the variant C0.

    Returns:
        Summary of the stored run.

    Raises:
        RuntimeError: data, company parameters or AI Core binding missing.
        ValueError: unknown variant or method, or a cycle without cut-off.
    """
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {VALID_VARIANTS}")
    if band_method not in CALIBRATION_METHODS:
        raise ValueError(f"Unsupported band_method {band_method!r}; expected one of {CALIBRATION_METHODS}")
    ensure_hana_ready()
    co = company_code.upper()
    cfg = config or load_forecast_config(use_rpt_cache=use_rpt_cache)

    def report(step: str, percent: int) -> None:
        logger.info("[%s %s] %s (%d%%)", co, origin_cycle, step, percent)
        if progress_cb is not None:
            progress_cb(step, percent)

    report("1/6 Validating & loading ARCF_DP_* Data Products from HANA", 10)
    if check_dp_readiness(co).get("ARCF_DP_INVOICE", 0) == 0:
        raise RuntimeError(
            f"ARCF_DP_INVOICE has no rows for company code {co!r}. "
            "Populate SAP BDC Data Products (or run api/scripts/seed_hana.py) before running the RPT pipeline."
        )
    load_id, load_warnings = check_load(fetch_load_log(co))
    company = get_company_config(co)
    fx_book = FxRateBook.from_db(co)
    if fx_book.empty:
        raise RuntimeError(
            f"No FX rates found in ARCF_FX_RATE_MONTHLY for company code {co!r}. "
            "Populate FX rates before running the RPT pipeline."
        )
    client = rpt_client or SAPRPTClient(
        model_name=cfg.model_name, model_version=cfg.model_version, use_cache=use_rpt_cache and cfg.use_rpt_cache, offline=cfg.rpt_offline
    )
    if rpt_client is None and not cfg.rpt_offline and not client.is_configured():
        raise RuntimeError(
            "SAP AI Core service binding is not configured. "
            "Bind an AI Core instance (VCAP_SERVICES / vcap-local.json) or enable RPT_OFFLINE=1 with a populated cache."
        )
    calendar = fetch_dp_cycle_calendar(co)
    plan = resolve_cutoffs(calendar, origin_cycle, cutoff_date, cfg.first_cut_month)
    inputs = load_inputs(co, cfg)

    def fx_rate(ccy: str) -> float:
        return float(fx_book.rate(ccy, origin_cycle).value)

    variant, data_warnings = check_inputs(
        inputs, plan, origin_cycle=origin_cycle, variant=variant, allow_c0=allow_c0, config=cfg, currencies=company.currencies, fx_rate=fx_rate
    )

    def regress(ctx: pd.DataFrame, qry: pd.DataFrame, features, target: str) -> pd.DataFrame:
        return client.regress_frame(ctx, qry, features, target, batch_rows=cfg.batch_rows, use_cache=use_rpt_cache)

    result = compute_cycle(
        inputs, plan, origin_cycle=origin_cycle, variant=variant, config=cfg, rpt_regress_fn=regress,
        fx_rate=fx_rate, currencies=company.currencies, hedged=company.hedged_currencies,
        with_unlinked=with_unlinked, progress=report,
    )
    past, past_warnings = past_forecasts(
        co, variant=variant, origin_cycle=origin_cycle, calendar=calendar, bank_actuals=inputs.bank_actuals, with_unlinked=with_unlinked
    )
    current = pd.concat(
        [
            result.lines.rename(columns={"CCY": "SEGMENT", "TOTAL_DC": "FORECAST"})[["H", "TARGET_MONTH", "SEGMENT", "FORECAST", "IND_SD"]],
            result.segments[["H", "TARGET_MONTH", "SEGMENT", "FORECAST", "IND_SD"]],
        ],
        ignore_index=True,
    )
    bands = calibrate_cycle(current, past, origin_cycle=origin_cycle, method=band_method)
    # Invoice postings range: own k, learned on past invoice forecasts against the invoices really posted.
    inv_past = past_invoice_forecasts(
        co, variant=variant, origin_cycle=origin_cycle, cutoffs=calendar_cutoffs(calendar), bank_actuals=inputs.bank_actuals
    )
    inv_bands = calibrate_invoice_lines(result.lines, inv_past, origin_cycle=origin_cycle, method=band_method)

    report("6/6 Persisting immutable run, org detail, & drill-down to SAP HANA", 95)
    group = company.business_group
    lines = build_line_records(result, bands, business_group=group, hedged=company.hedged_currencies, invoice_bands=inv_bands)
    warnings = [*load_warnings, *data_warnings, *result.warnings, *past_warnings]
    segments = [
        segment_record(
            r.TARGET_MONTH, r.H, r.SEGMENT, r.IND_SD, (r.SD_U / r.IND_SD) ** 2 if r.IND_SD > 0 else 0.0, bands[(int(r.H), r.SEGMENT)]
        )
        for r in result.segments.itertuples(index=False)
    ]
    run_id = repo.save_new_forecast_run(
        run_meta={
            "origin_cycle": origin_cycle, "company_code": co, "bg": group, "variant": variant, "band_method": band_method,
            "with_unlinked": with_unlinked, "cutoff_date": plan.cutoff.strftime("%Y-%m-%d"), "download_date": plan.download_date,
            "plan_role": result.layer_c.plan_role, "plan_snapshot_date": result.layer_c.plan_snapshot_date, "run_type": RUN_TYPE_FULL,
            "data_warnings": warnings, "load_id": load_id,
        },
        lines=lines, actor_user=actor_user, actor_role=actor_role, sync_open_draft=True, org_detail=result.layer_c.org_detail,
        drilldown_items=result.drilldown, segments=segments,
    )
    return {
        "run_id": run_id, "origin_cycle": origin_cycle, "company_code": co, "variant": variant, "band_method": band_method,
        "with_unlinked": with_unlinked, "cutoff_date": plan.cutoff.strftime("%Y-%m-%d"), "lines_count": len(lines),
        "org_detail_count": len(result.layer_c.org_detail), "drilldown_count": len(result.drilldown),
        "warnings": warnings, "rpt_stats": dict(client.stats),
    }


def _execute_full_pipeline_job(
    job_id: str,
    *,
    origin_cycle: str,
    company_code: str,
    variant: str,
    band_method: str,
    with_unlinked: bool,
    cutoff_date: Optional[str],
    use_rpt_cache: bool,
    actor_user: str,
    actor_role: str,
) -> None:
    """Background worker executing ``run_forecast_cycle`` and updating ``ARCF_RECALC_JOBS``."""
    try:
        def _progress(step: str, pct: int) -> None:
            repo.update_recalc_job(job_id, status="RUNNING", current_step=step[:60], progress_pct=pct)

        result = run_forecast_cycle(
            origin_cycle=origin_cycle,
            company_code=company_code,
            variant=variant,
            band_method=band_method,
            with_unlinked=with_unlinked,
            cutoff_date=cutoff_date,
            use_rpt_cache=use_rpt_cache,
            actor_user=actor_user,
            actor_role=actor_role,
            progress_cb=_progress,
        )
        repo.update_recalc_job(
            job_id,
            status="COMPLETED",
            current_step="Completed",
            progress_pct=100,
            result_run_id=result["run_id"],
        )
        try:
            from ..services.ai_guidance_service import trigger_cycle_alerts_precompute_from_thread

            trigger_cycle_alerts_precompute_from_thread(origin_cycle, company_code)
        except Exception as exc:  # pragma: no cover - non-fatal background trigger
            logger.warning("Could not schedule post-pipeline AI guidance precompute: %s", exc)
    except Exception as exc:
        logger.exception("RPT forecast pipeline job %s failed", job_id)
        repo.update_recalc_job(
            job_id,
            status="FAILED",
            current_step="Failed",
            progress_pct=100,
            error_message=str(exc),
        )


def start_full_pipeline_async(
    *,
    origin_cycle: str,
    company_code: str,
    variant: str = "PLAN_ORG",
    band_method: str = "rms_student_t",
    with_unlinked: bool = True,
    cutoff_date: Optional[str] = None,
    use_rpt_cache: bool = True,
    actor_user: str = "system",
    actor_role: str = "hedge_manager",
) -> Dict[str, Any]:
    """Create a tracked job row in HANA and launch the background RPT forecasting worker."""
    job = repo.create_recalc_job(
        origin_cycle=origin_cycle,
        company_code=company_code,
        mode="full_pipeline",
        variant=variant,
        band_method=band_method,
        with_unlinked=with_unlinked,
        triggered_by=actor_user,
    )
    thread = threading.Thread(
        target=_execute_full_pipeline_job,
        kwargs={
            "job_id": job["job_id"],
            "origin_cycle": origin_cycle,
            "company_code": company_code,
            "variant": variant,
            "band_method": band_method,
            "with_unlinked": with_unlinked,
            "cutoff_date": cutoff_date,
            "use_rpt_cache": use_rpt_cache,
            "actor_user": actor_user,
            "actor_role": actor_role,
        },
        daemon=True,
    )
    thread.start()
    return job
