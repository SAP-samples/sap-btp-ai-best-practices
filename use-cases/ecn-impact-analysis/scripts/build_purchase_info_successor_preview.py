"""Build a targeted Purchase Info Record successor preview without publishing it.

The command reads the active Purchase Info Record dataset and currently stored
ECN snapshots, then creates a local XLSX review artifact. It never inserts,
publishes, activates, or deletes HANA data.

Example:
    PYTHONPATH=api api/.venv/bin/python scripts/build_purchase_info_successor_preview.py \
      --price-csv 'SAP AI4U - Purchase Info Record3+Price.csv' \
      --output /tmp/purchase-info-successor-preview.xlsx
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / "api" / ".env")

from app.ecn.api_models import EcnListQuery
from app.ecn.reference_data.models import ReferenceDatasetType
from app.ecn.reference_data.parsers import parse_purchase_info_price_csv
from app.ecn.reference_data.purchase_info_price_coverage import (
    assess_price_overlay_coverage,
)
from app.ecn.reference_data.purchase_info_reconciliation import (
    MaterialPlant,
    reconcile_targeted_purchase_info,
)
from app.ecn.reference_data.purchase_info_successor_preview import (
    build_purchase_info_successor_workbook,
)
from app.ecn.services.snapshots import SnapshotService, material_brief
from app.persistence.artifact_repository import ArtifactRepository
from app.persistence.codec import normalize_row_keys
from app.persistence.ecn_repository import EcnRepository
from app.persistence.hana import create_hana_engine
from app.persistence.reference_dataset_repository import ReferenceDatasetRepository
from app.persistence.table_contracts import PersistenceTableNames, quote_identifier


def parse_args() -> argparse.Namespace:
    """Read the local source and destination paths for one preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--price-csv",
        type=Path,
        required=True,
        help="UTF-8 Purchase Info price CSV; it is read but never uploaded.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Local XLSX preview path. The file is not published or activated.",
    )
    return parser.parse_args()


def _active_purchase_info_dataset(repository: ReferenceDatasetRepository):
    """Return exactly one active Purchase Info Record baseline dataset."""
    active = [
        record
        for record in repository.list()
        if record.active and record.dataset_type is ReferenceDatasetType.PURCHASE_INFO_RECORDS
    ]
    if len(active) != 1:
        raise RuntimeError(
            "Expected exactly one active PURCHASE_INFO_RECORDS dataset; "
            f"found {len(active)}. Resolve the active baseline before previewing a successor."
        )
    return active[0]


def _read_baseline_rows(engine: Any, tables: PersistenceTableNames, dataset_id: str) -> list[dict[str, object]]:
    """Read source values and coordinates from the immutable active baseline."""
    table = quote_identifier(tables.purchase_info_row)
    columns = (
        "SHEET_NAME", "SOURCE_ROW_NUMBER", "INFO_RECORD", "VENDOR", "SUPPLIER_NAME",
        "MATERIAL_NUMBER", "PLANT_CODE", "PURCHASING_GROUP", "CATEGORY", "TAX_CODE",
        "FIXED_FIRM_DATE",
    )
    selected = ", ".join(f'"{column}"' for column in columns)
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                f"SELECT {selected} FROM {table} "
                'WHERE "DATASET_ID" = :dataset_id ORDER BY "SOURCE_ROW_NUMBER"'
            ),
            {"dataset_id": dataset_id},
        ).mappings().all()
    return [{key.lower(): value for key, value in normalize_row_keys(row).items()} for row in rows]


def _relevant_procurement_permission_pairs(
    service: SnapshotService, ecn_repository: EcnRepository
) -> set[MaterialPlant]:
    """Derive exactly the Material + Plant pairs shown in Procurement Permission.

    The customer-facing table is built from material-master procurement rows,
    not every rule-derived BOM location. Restricting this preview to the same
    rows prevents a successor from being expanded for plants that the table
    does not display.
    """
    # Snapshot construction normally fills a nullable list-page cache. A preview
    # must be read-only, so suppress that optional cache write.
    service._store_plant_labels = lambda _ecn_row_id, _snapshot: None  # type: ignore[method-assign]
    pairs: set[MaterialPlant] = set()
    for ecn_row_id in ecn_repository.list_matching_ecn_ids(EcnListQuery()):
        snapshot = service.get(ecn_row_id)
        for obj in snapshot.get("objects", []):
            material = obj.get("number")
            if not obj.get("technical") or not isinstance(material, str) or not material.strip():
                continue
            for sourcing in material_brief(snapshot, obj).get("sourcing", []):
                plant_code = sourcing.get("plant_code")
                if isinstance(plant_code, str) and plant_code.strip():
                    pairs.add((material, plant_code))
    return pairs


def _price_rows(path: Path) -> tuple[list[dict[str, object]], str]:
    """Parse price rows and preserve coordinates used by the review manifest."""
    content = path.read_bytes()
    parsed = parse_purchase_info_price_csv(
        content,
        artifact_id="00000000-0000-4000-8000-000000000099",
    )
    rows = [
        {
            **row.values,
            "sheet_name": row.sheet_name,
            "source_row_number": row.source_row_number,
        }
        for row in parsed.rows
    ]
    return rows, hashlib.sha256(content).hexdigest()


def main() -> int:
    """Write one local successor preview and print only safe aggregate counts."""
    args = parse_args()
    if args.output.suffix.casefold() != ".xlsx":
        raise SystemExit("--output must end with .xlsx so it can be validated as a Purchase Info workbook.")

    engine = create_hana_engine()
    tables = PersistenceTableNames()
    try:
        references = ReferenceDatasetRepository(engine, tables)
        baseline = _active_purchase_info_dataset(references)
        baseline_rows = _read_baseline_rows(engine, tables, baseline.dataset_id)
        ecn_repository = EcnRepository(engine, tables)
        snapshots = SnapshotService(
            ecn_repository,
            ArtifactRepository(engine, tables),
            references,
            engine,
            tables,
        )
        relevant_pairs = _relevant_procurement_permission_pairs(snapshots, ecn_repository)
        price_rows, price_sha256 = _price_rows(args.price_csv)
        reconciliation = reconcile_targeted_purchase_info(
            baseline_rows,
            price_rows,
            relevant_pairs,
        )
        price_coverage = assess_price_overlay_coverage(price_rows, relevant_pairs)
        workbook = build_purchase_info_successor_workbook(
            reconciliation,
            baseline_dataset_id=baseline.dataset_id,
            price_source_sha256=price_sha256,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(workbook)
        print(json.dumps({
            "status": "PREVIEW_CREATED_NOT_PUBLISHED",
            "output": str(args.output),
            "baseline_dataset_id": baseline.dataset_id,
            "procurement_permission_material_plant_pairs": len(relevant_pairs),
            "baseline_rows_carried_forward": reconciliation.carried_forward_count,
            "targeted_material_plant_pairs_added": reconciliation.targeted_pair_count,
            "price_csv_rows_added": reconciliation.targeted_price_csv_count,
            "successor_rows": len(reconciliation.rows),
            "uncovered_material_plant_pairs": len(reconciliation.uncovered_target_pairs),
            "source_price_available_pairs": price_coverage.count("SOURCE_PRICE_AVAILABLE"),
            "zero_price_review_pairs": price_coverage.count("ZERO_PRICE_REVIEW"),
            "multiple_source_prices_review_pairs": price_coverage.count("MULTIPLE_SOURCE_PRICES_REVIEW"),
            "source_price_not_supplied_pairs": price_coverage.count("NOT_SUPPLIED"),
        }, sort_keys=True))
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
