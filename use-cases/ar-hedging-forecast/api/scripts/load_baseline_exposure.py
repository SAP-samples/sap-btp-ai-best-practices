"""Load the figures of the customer's current process into ``ARCF_BASELINE_EXPOSURE``.

Input: a CSV with the columns ORIGIN_CYCLE (YYYY-MM), CURRENCY, RECEIPTS_DC (receipts expected for the next
month) and EXPECTED_INVOICES_DC (invoices expected for the next month); empty cells are allowed. By default
the script only shows what it would write; ``--apply`` replaces the rows of the company code.

Examples (repository root):
    PYTHONPATH=api .venv/bin/python api/scripts/load_baseline_exposure.py --company-code <CODE> --csv <file.csv>
    PYTHONPATH=api .venv/bin/python api/scripts/load_baseline_exposure.py --company-code <CODE> --csv <file.csv> --apply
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

from app.db.connection import get_engine  # noqa: E402
from app.db.schema import ensure_hana_ready  # noqa: E402

COLUMNS = ("ORIGIN_CYCLE", "CURRENCY", "RECEIPTS_DC", "EXPECTED_INVOICES_DC")


def read_baseline(path: Path) -> pd.DataFrame:
    """Read and check the input file.

    Args:
        path: CSV file.

    Returns:
        One row per cycle and currency.

    Raises:
        ValueError: missing columns, or a cycle and currency twice.
    """
    df = pd.read_csv(path, dtype={"ORIGIN_CYCLE": str, "CURRENCY": str})
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df[list(COLUMNS)].dropna(subset=["RECEIPTS_DC", "EXPECTED_INVOICES_DC"], how="all")
    df["CURRENCY"] = df["CURRENCY"].str.strip().str.upper()
    if df.duplicated(["ORIGIN_CYCLE", "CURRENCY"]).any():
        raise ValueError(f"{path}: a cycle and currency appear twice")
    return df


def main() -> int:
    """Show or write the figures of one company code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company-code", required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Write the figures (default: only show them)")
    args = parser.parse_args()
    load_dotenv(API_DIR / ".env")
    df = read_baseline(args.csv)
    print(df.groupby("ORIGIN_CYCLE")[["RECEIPTS_DC", "EXPECTED_INVOICES_DC"]].count().to_string())
    if not args.apply:
        print("Nothing written (use --apply).")
        return 0
    ensure_hana_ready()
    company = args.company_code.strip().upper()
    with get_engine().begin() as conn:
        conn.execute(text('DELETE FROM "ARCF_BASELINE_EXPOSURE" WHERE "COMPANY_CODE" = :co'), {"co": company})
        for r in tqdm(df.itertuples(index=False), total=len(df), desc="write", unit="row"):
            conn.execute(
                text(
                    'INSERT INTO "ARCF_BASELINE_EXPOSURE" '
                    '("COMPANY_CODE", "ORIGIN_CYCLE", "CURRENCY", "RECEIPTS_DC", "EXPECTED_INVOICES_DC", "SOURCE") '
                    "VALUES (:co, :cycle, :ccy, :receipts, :invoices, :source)"
                ),
                {
                    "co": company, "cycle": r.ORIGIN_CYCLE, "ccy": r.CURRENCY,
                    "receipts": None if pd.isna(r.RECEIPTS_DC) else float(r.RECEIPTS_DC),
                    "invoices": None if pd.isna(r.EXPECTED_INVOICES_DC) else float(r.EXPECTED_INVOICES_DC),
                    "source": args.csv.name,
                },
            )
    print(f"Written: {len(df)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
