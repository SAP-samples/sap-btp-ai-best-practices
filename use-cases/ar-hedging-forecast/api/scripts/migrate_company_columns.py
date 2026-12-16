"""One-time migration: fill the company code of tables that did not have one, and remove test rows.

* ``ARCF_DP_PAYMENT_TERMS`` and ``ARCF_ORG_DETAIL``: rows without company code get the given one.
* With ``--delete-company``, the rows of a company code left by test runs are deleted from every ``ARCF_*``
  table that has a company code (and their lines and submissions).

By default the script only counts the rows; ``--apply`` writes. Deleting cannot be undone.

Examples (repository root):
    PYTHONPATH=api .venv/bin/python api/scripts/migrate_company_columns.py --company-code <CODE>
    PYTHONPATH=api .venv/bin/python api/scripts/migrate_company_columns.py --company-code <CODE> --delete-company DEMO
    PYTHONPATH=api .venv/bin/python api/scripts/migrate_company_columns.py --company-code <CODE> --apply
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from typing import List, Tuple

from dotenv import load_dotenv
from sqlalchemy import text

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.db.connection import get_engine  # noqa: E402
from app.db.schema import TABLE_SPECS, ensure_hana_ready  # noqa: E402
from app.forecasting.hana_sources import hana_table_present  # noqa: E402

FILL_TABLES = ("ARCF_DP_PAYMENT_TERMS", "ARCF_ORG_DETAIL")


def delete_statements() -> List[Tuple[str, str]]:
    """Tables with rows of a company code and the condition that finds them, children first."""
    child = (
        ("ARCF_SUBMISSION_LINES", '"SUBMISSION_ID" IN (SELECT "SUBMISSION_ID" FROM "ARCF_SUBMISSIONS" WHERE "COMPANY_CODE" = :co)'),
        ("ARCF_ORG_DETAIL", '"RUN_ID" IN (SELECT "RUN_ID" FROM "ARCF_FORECAST_RUNS" WHERE "COMPANY_CODE" = :co)'),
    )
    own = [(t, '"COMPANY_CODE" = :co') for t, spec in TABLE_SPECS.items() if any(c[0] == "COMPANY_CODE" for c in spec)]
    return [*child, *own]


def has_condition_columns(conn, table: str, condition: str) -> bool:
    """Whether a table exists with the columns of a condition (a schema that is not migrated yet lacks some)."""
    if not hana_table_present(conn, table):
        return False
    present = {str(c).upper() for c in conn.execute(text(f'SELECT * FROM "{table}" WHERE 1 = 0')).keys()}
    return condition.split('"')[1] in present


def main() -> int:
    """Count or write."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company-code", required=True, help="Company code of the rows that have none")
    parser.add_argument("--delete-company", default="", help="Company code of test rows to delete")
    parser.add_argument("--apply", action="store_true", help="Write (default: only count)")
    args = parser.parse_args()
    load_dotenv(API_DIR / ".env")
    company, unwanted = args.company_code.strip().upper(), args.delete_company.strip().upper()
    if unwanted and unwanted == company:
        parser.error("--delete-company must be another company code")
    engine = get_engine()
    if args.apply:
        ensure_hana_ready()  # adds the new columns
    with (engine.begin() if args.apply else engine.connect()) as conn:
        for table in FILL_TABLES:
            if not args.apply:
                total = conn.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar()
                print(f"{table}: {total} rows; the ones without company code would get {company}")
            else:
                done = conn.execute(text(f'UPDATE "{table}" SET "COMPANY_CODE" = :co WHERE "COMPANY_CODE" IS NULL'), {"co": company}).rowcount
                print(f"{table}: {done} rows now belong to {company}")
        for table, condition in delete_statements() if unwanted else []:
            if not has_condition_columns(conn, table, condition):
                continue
            count = conn.execute(text(f'SELECT COUNT(*) FROM "{table}" WHERE {condition}'), {"co": unwanted}).scalar()
            if not count:
                continue
            if args.apply:
                conn.execute(text(f'DELETE FROM "{table}" WHERE {condition}'), {"co": unwanted})
            print(f"{table}: {count} rows of {unwanted} {'deleted' if args.apply else 'would be deleted'}")
    if not args.apply:
        print("Nothing written (use --apply).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
