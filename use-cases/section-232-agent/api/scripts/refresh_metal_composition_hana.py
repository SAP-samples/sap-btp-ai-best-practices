"""Refresh the denormalized metal-composition serving table in SAP HANA.

Reads the Material Master sheet of a workbook and replaces the rows of the
serving table in one transaction. The table is created when it is missing
(for example on a new HANA instance), so this is also the first load.

HANA credentials come from the service binding: inside Cloud Foundry from
VCAP_SERVICES, locally from vcap-local.json (run
``python scripts/setup_local_bindings.py local`` from the repo root first).
Without --workbook-path the workbook in METAL_COMPOSITION_WORKBOOK_PATH
(api/.env) is used.

Examples (from the repository root):
    python api/scripts/refresh_metal_composition_hana.py
    python api/scripts/refresh_metal_composition_hana.py --workbook-path "data/new_data/Material Master.xlsb"
    python api/scripts/refresh_metal_composition_hana.py --workbook-path "outputs/anonymized_material_master_sample.xlsx"
    python api/scripts/refresh_metal_composition_hana.py --hana-table METAL_COMPOSITION_SERVING
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from tqdm import tqdm


API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.services.metal_composition.config import MetalCompositionSettings, get_settings  # noqa: E402
from app.services.metal_composition.hana_refresh import refresh_metal_composition_hana  # noqa: E402
from app.utils.hana import HANAConnection  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for a Material Master HANA refresh.

    Returns:
        Parsed namespace containing optional workbook, sheet, schema, and table overrides.
    """

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook-path", type=Path, default=None)
    parser.add_argument("--sheet-name", type=str, default=None)
    parser.add_argument("--hana-schema", type=str, default=None)
    parser.add_argument("--hana-table", type=str, default=None)
    return parser.parse_args()


def build_settings(args: argparse.Namespace) -> MetalCompositionSettings:
    """Build refresh settings from environment configuration and CLI overrides.

    Args:
        args: Parsed CLI arguments from ``parse_args``.

    Returns:
        Metal composition settings configured for a HANA refresh run.
    """

    settings = get_settings()
    return replace(
        settings,
        workbook_path=(args.workbook_path or settings.workbook_path).resolve(),
        data_source="hana",
        hana_schema=(args.hana_schema if args.hana_schema is not None else settings.hana_schema).strip(),
        hana_table=(args.hana_table if args.hana_table is not None else settings.hana_table).strip(),
        sheet_name=args.sheet_name or settings.sheet_name,
    )


def main() -> None:
    """Check the HANA target, then run the refresh and print the JSON result.

    The target schema is printed before anything is written, so the operator
    can see where the rows go. Returns None; the refresh result is written to
    standard output.
    """

    args = parse_args()
    settings = build_settings(args)

    with tqdm(total=2, desc="Material Master", unit="step") as progress:
        progress.set_postfix_str("checking HANA")
        connection = HANAConnection()
        try:
            target_schema = settings.hana_schema or connection.current_schema()
        finally:
            connection.disconnect()
        tqdm.write(f"Target HANA schema: {target_schema}; table: {settings.hana_table}")
        tqdm.write(f"Workbook: {settings.workbook_path.name} (sheet {settings.sheet_name})")
        progress.update(1)

        progress.set_postfix_str("reading workbook and writing HANA")
        result = refresh_metal_composition_hana(settings.workbook_path, settings=settings)
        progress.update(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
