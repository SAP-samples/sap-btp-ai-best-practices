"""Load the HTS catalog chapter CSVs into SAP HANA (source files and compiled tables).

The files are stored in the HTS source-file table (what the Settings page
lists) and the compiled catalog and code map tables are rebuilt from the full
stored source set, exactly like a Settings upload. Missing tables are created.

HANA credentials come from the service binding: inside Cloud Foundry from
VCAP_SERVICES, locally from vcap-local.json (run
``python scripts/setup_local_bindings.py local`` from the repo root first).

Examples (from the repository root):
    python api/scripts/refresh_hts_hana_catalog.py
    python api/scripts/refresh_hts_hana_catalog.py --csv-dir data/hts_chapters
    python api/scripts/refresh_hts_hana_catalog.py --csv-dir data/hts_chapters --code-map-path data/hts_chapters/hts_code_map.csv
    python api/scripts/refresh_hts_hana_catalog.py --hana-schema MY_SCHEMA --catalog-table HTS_2026_CATALOG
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
from app.services.metal_composition.hts_catalog_publish import (  # noqa: E402
    publish_hts_catalog_sources,
    read_hts_catalog_directory,
)
from app.services.metal_composition.hts_catalog_sources import HTSCatalogSourceStore  # noqa: E402
from app.utils.hana import HANAConnection  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse the CLI arguments.

    Returns:
        Namespace with optional ``csv_dir``, ``code_map_path``, ``hana_schema``,
        ``catalog_table`` and ``code_map_table`` overrides.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv-dir", type=Path, default=None, help="Directory with chapterNN.csv files.")
    parser.add_argument("--code-map-path", type=Path, default=None, help="Code map CSV (default: <csv-dir>/hts_code_map.csv).")
    parser.add_argument("--hana-schema", type=str, default=None, help="Schema for the HTS tables (default: the binding's).")
    parser.add_argument("--catalog-table", type=str, default=None, help="Compiled catalog table name.")
    parser.add_argument("--code-map-table", type=str, default=None, help="Compiled code map table name.")
    return parser.parse_args()


def build_settings(args: argparse.Namespace) -> MetalCompositionSettings:
    """Apply the CLI overrides to the configured settings.

    The source directory also becomes the store's seed directory, so a first
    run on an empty instance never seeds files from another directory.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Settings for this run.
    """
    settings = get_settings()
    csv_dir = (args.csv_dir or settings.hts_catalog_dir).resolve()
    code_map_path = (args.code_map_path or (csv_dir / "hts_code_map.csv")).resolve()
    return replace(
        settings,
        hts_catalog_dir=csv_dir,
        hts_code_map_path=code_map_path,
        hts_hana_schema=(args.hana_schema if args.hana_schema is not None else settings.hts_hana_schema).strip(),
        hts_catalog_hana_table=(args.catalog_table or settings.hts_catalog_hana_table).strip(),
        hts_code_map_hana_table=(args.code_map_table or settings.hts_code_map_hana_table).strip(),
    )


def main() -> None:
    """Check the HANA target, validate the CSVs, then publish them.

    Prints the target schema first and a JSON summary (file and row counts)
    at the end. Exits with an error message when a step fails.
    """
    args = parse_args()
    settings = build_settings(args)

    with tqdm(total=3, desc="HTS catalog", unit="step") as progress:
        progress.set_postfix_str("checking HANA")
        connection = HANAConnection()
        try:
            target_schema = settings.hts_hana_schema or connection.current_schema()
        finally:
            connection.disconnect()
        tqdm.write(f"Target HANA schema: {target_schema}")
        progress.update(1)

        progress.set_postfix_str("validating CSVs")
        uploads = read_hts_catalog_directory(settings.hts_catalog_dir, settings.hts_code_map_path)
        tqdm.write(f"Validated {len(uploads)} file(s) from {settings.hts_catalog_dir}")
        progress.update(1)

        progress.set_postfix_str("writing HANA tables")
        result = publish_hts_catalog_sources(settings, HTSCatalogSourceStore(settings), uploads)
        progress.update(1)

    print(
        json.dumps(
            {
                "status": "completed",
                "hana_schema": target_schema,
                "source_files_table": settings.hts_catalog_sources_table,
                "catalog_table": settings.hts_catalog_hana_table,
                "code_map_table": settings.hts_code_map_hana_table,
                "stored_file_count": result.stored_file_count,
                "overwritten_file_count": result.overwritten_file_count,
                "catalog_row_count": result.catalog_row_count,
                "code_map_row_count": result.code_map_row_count,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
