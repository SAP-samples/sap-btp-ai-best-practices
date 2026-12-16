"""Fill the standard deviation of the forecast lines of the initial seed.

The lines of the initial seed were stored without their deviation (``IND_SD_DC``). It can be recovered from
the stored range (``app.forecasting.uncertainty.invert_ind_sd``). By default the script only shows what it
would write; ``--apply`` writes it.

Examples (repository root):
    PYTHONPATH=api .venv/bin/python api/scripts/backfill_ind_sd.py --company-code <CODE>
    PYTHONPATH=api .venv/bin/python api/scripts/backfill_ind_sd.py --company-code <CODE> --apply
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import text
from tqdm import tqdm

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.db.connection import get_engine, row_to_dict  # noqa: E402
from app.forecasting.calibration import RUN_TYPE_SEED, line_sd  # noqa: E402


def read_seed_lines(conn, company_code: str) -> pd.DataFrame:
    """Forecast lines of the initial seed with their band method.

    Args:
        conn: open connection.
        company_code: company code.

    Returns:
        Lines with lower-case columns; ``band_n_past_obs`` is empty where the column does not exist yet.
    """
    rows = conn.execute(
        text(
            """
            SELECT l.*, r."BAND_METHOD", r."RUN_TYPE"
            FROM "ARCF_FORECAST_LINES" l JOIN "ARCF_FORECAST_RUNS" r ON l."RUN_ID" = r."RUN_ID"
            WHERE r."COMPANY_CODE" = :co AND r."RUN_TYPE" = :rt
            ORDER BY l."ORIGIN_CYCLE", l."HORIZON", l."CURRENCY"
            """
        ),
        {"co": company_code, "rt": RUN_TYPE_SEED},
    ).mappings().all()
    frame = pd.DataFrame([row_to_dict(r) for r in rows])
    if not frame.empty and "band_n_past_obs" not in frame:
        frame["band_n_past_obs"] = None
    return frame


def main() -> int:
    """Show or write the recovered deviations."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company-code", required=True)
    parser.add_argument("--apply", action="store_true", help="Write the deviations (default: only show them)")
    args = parser.parse_args()
    load_dotenv(API_DIR / ".env")
    engine = get_engine()
    with engine.connect() as conn:
        lines = read_seed_lines(conn, args.company_code.upper())
    missing = lines[lines["ind_sd_dc"].isna()] if not lines.empty else lines
    found = [(r.line_id, line_sd(r, lines)) for r in tqdm(list(missing.itertuples(index=False)), desc="recover deviations", unit="line")]
    values = [(line_id, round(sd, 2)) for line_id, sd in found if sd is not None]
    print(f"Lines without deviation: {len(found)}; recovered: {len(values)}; not recoverable: {len(found) - len(values)}")
    if not args.apply:
        print("Nothing written (use --apply).")
        return 0
    with engine.begin() as conn:
        for line_id, sd in tqdm(values, desc="write", unit="line"):
            conn.execute(text('UPDATE "ARCF_FORECAST_LINES" SET "IND_SD_DC" = :sd WHERE "LINE_ID" = :id'), {"sd": sd, "id": line_id})
    print(f"Written: {len(values)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
