"""CLI / scheduled batch entrypoint for running one multi-horizon AR cash forecast cycle.

Reads canonical SAP BDC Data Products (``ARCF_DP_*`` + ``ARCF_FX_RATE_MONTHLY``) from SAP HANA,
runs Layers A, B, C, Model F, Unlinked Cash ``U``, and out-of-sample band calibration via
SAP-RPT-1.6, and commits an immutable run into ``ARCF_*``.

Usage (from repository root or Cloud Foundry Task):
    PYTHONPATH=api python3 -m app.forecasting.run_cycle \\
        --origin 2026-08 --company-code DEMO --variant PLAN_ORG --band-method rms_student_t
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from dotenv import load_dotenv

from ..integrations.local_bindings import load_local_bindings
from .config import load_forecast_config
from .engine import VALID_VARIANTS, run_forecast_cycle
from .uncertainty import CALIBRATION_METHODS


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one multi-horizon AR cash forecast cycle from ARCF_DP_* HANA tables."
    )
    parser.add_argument("--origin", required=True, help="Origin forecast cycle YYYY-MM (e.g. 2026-08)")
    parser.add_argument(
        "--company-code",
        default=os.getenv("COMPANY_CODE", ""),
        help="Company code (defaults to COMPANY_CODE env var)",
    )
    parser.add_argument("--variant", choices=VALID_VARIANTS, default="PLAN_ORG")
    parser.add_argument("--band-method", choices=CALIBRATION_METHODS, default="rms_student_t")
    parser.add_argument("--cutoff-date", default=None, help="Optional explicit cut-off date YYYY-MM-DD")
    parser.add_argument("--no-unlinked", action="store_true", help="Exclude unlinked cash receipts U")
    parser.add_argument("--allow-c0", action="store_true", help="Without a sales plan, use the recent average and store variant C0")
    parser.add_argument("--no-cache", action="store_true", help="Bypass ARCF_RPT_CACHE and call AI Core fresh")
    parser.add_argument("--offline", action="store_true", help="Require every RPT call to hit ARCF_RPT_CACHE")
    parser.add_argument("--actor", default="scheduled-batch", help="Audit actor username")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    api_dir = Path(__file__).resolve().parents[2]
    load_dotenv(api_dir / ".env")
    load_local_bindings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    args = parse_args(argv)
    company_code = (args.company_code or os.getenv("COMPANY_CODE", "")).strip().upper()
    if not company_code:
        print("Error: --company-code is required (or set COMPANY_CODE).", file=sys.stderr)
        return 2

    cfg = load_forecast_config(
        use_rpt_cache=not args.no_cache,
        rpt_offline=bool(args.offline),
    )
    result = run_forecast_cycle(
        origin_cycle=args.origin,
        company_code=company_code,
        variant=args.variant,
        band_method=args.band_method,
        with_unlinked=not args.no_unlinked,
        cutoff_date=args.cutoff_date,
        use_rpt_cache=not args.no_cache,
        actor_user=args.actor,
        actor_role="system",
        config=cfg,
        allow_c0=args.allow_c0,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
