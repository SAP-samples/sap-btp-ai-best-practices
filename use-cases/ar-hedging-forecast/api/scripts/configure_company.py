"""Set the parameters of a company code in ``ARCF_COMPANY_CONFIG``.

By default the script only shows the current and the new values; ``--apply`` writes them.

Examples (repository root):
    PYTHONPATH=api .venv/bin/python api/scripts/configure_company.py --company-code <CODE> \\
        --business-group <GROUP> --local-currency EUR --hedged-currencies CHF,GBP,USD
    PYTHONPATH=api .venv/bin/python api/scripts/configure_company.py --company-code <CODE> \\
        --business-group <GROUP> --local-currency EUR --hedged-currencies CHF,GBP,USD --apply
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import text

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.db.connection import get_engine, row_to_dict  # noqa: E402
from app.db.schema import ensure_hana_ready  # noqa: E402
from app.forecasting.hana_sources import hana_table_present  # noqa: E402


def main() -> int:
    """Show or write the parameters of one company code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company-code", required=True)
    parser.add_argument("--business-group", required=True)
    parser.add_argument("--local-currency", default="EUR")
    parser.add_argument("--hedged-currencies", required=True, help="Comma-separated currencies that Treasury hedges")
    parser.add_argument("--apply", action="store_true", help="Write the values (default: only show them)")
    args = parser.parse_args()
    load_dotenv(API_DIR / ".env")
    values = {
        "co": args.company_code.strip().upper(),
        "bg": args.business_group.strip(),
        "local": args.local_currency.strip().upper(),
        "hedged": ",".join(sorted({c.strip().upper() for c in args.hedged_currencies.split(",") if c.strip()})),
    }
    engine = get_engine()
    with engine.connect() as conn:
        present = hana_table_present(conn, "ARCF_COMPANY_CONFIG")
        row = conn.execute(text('SELECT * FROM "ARCF_COMPANY_CONFIG" WHERE "COMPANY_CODE" = :co'), values).mappings().first() if present else None
    print("Current:", row_to_dict(row) if row else "no row")
    print("New:    ", values)
    if not args.apply:
        print("Nothing written (use --apply).")
        return 0
    ensure_hana_ready()
    with engine.begin() as conn:
        conn.execute(text('DELETE FROM "ARCF_COMPANY_CONFIG" WHERE "COMPANY_CODE" = :co'), values)
        conn.execute(
            text(
                'INSERT INTO "ARCF_COMPANY_CONFIG" ("COMPANY_CODE", "BUSINESS_GROUP", "LOCAL_CURRENCY", "HEDGED_CURRENCIES") '
                "VALUES (:co, :bg, :local, :hedged)"
            ),
            values,
        )
    print("Written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
