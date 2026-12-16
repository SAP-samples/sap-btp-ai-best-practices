"""Build the order inputs of the layer B parity test from local raw extracts (no HANA, no AI Core).

The test compares the layer B panel of ``api/`` with the research panel. That panel starts from the open
orders of every cut-off, which the ETL rebuilds from the raw sales tables (about 10 minutes). This script
does it once, in memory, and stores the result unrounded in the local research cache.

Example (repository root):
    PYTHONPATH=api:. .venv/bin/python tests/parity/build_order_inputs.py --company-code <CODE> \
        --extract-dir data/<CODE>/actuals --order-types <TYPE1>,<TYPE2>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from bdc_etl_reference.config import EtlConfig
from bdc_etl_reference.sd_orders import load_sd_tables, reconstruct_open_orders
from tests.parity import research_cache as rc

ITEM_COLUMNS = {
    "VBELN": "VBELN", "POSNR": "POSNR", "PAYER": "PAYER", "WAERK": "WAERK", "VKORG": "VKORG", "AUART": "AUART", "ZTERM": "ZTERM",
    "STATUS": "STATUS", "OPEN_DC": "OPEN_DC", "OPEN_LC": "OPEN_EUR", "ITEM_CREATED_DT": "ERDAT", "EDATU_T0": "EDATU_T0",
    "DELIVERED_SHARE": "DELIVERED_SHARE", "CONFIRMED_SHARE": "CONFIRMED_SHARE",
}


def main() -> int:
    """Rebuild the open orders of every cut-off and the invoice-order links, and store both."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--company-code", required=True)
    parser.add_argument("--extract-dir", type=Path, required=True)
    parser.add_argument("--order-types", required=True, help="Comma-separated sales order types")
    args = parser.parse_args()
    config = EtlConfig(company_code=args.company_code, order_types=tuple(args.order_types.split(",")))
    hist = load_sd_tables(args.extract_dir, rc.roots(), config)
    items = []
    for cut in tqdm(sorted(rc.cutoff_map().values()), desc="open orders", unit="cut"):
        oi = reconstruct_open_orders(hist, cut, lag_days=config.as_of_lag_days, fbl5n_mode=True)
        items.append(oi[list(ITEM_COLUMNS)].rename(columns=ITEM_COLUMNS).assign(ORIGIN=cut))
    rc.PARITY_INPUTS.mkdir(parents=True, exist_ok=True)
    pd.concat(items, ignore_index=True).to_parquet(rc.PARITY_INPUTS / "open_items.parquet", index=False)
    links = hist.invoice_order_links.rename(columns={"ORDER_ID": "VBELN", "ITEM_NO": "POSNR"})
    links[["ROOT_INVOICE_KEY", "VBELN", "POSNR", "ALLOC_SHARE"]].to_parquet(rc.PARITY_INPUTS / "links.parquet", index=False)
    print(f"Stored in {rc.PARITY_INPUTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
