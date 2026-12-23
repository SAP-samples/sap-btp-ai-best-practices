#!/usr/bin/env python3
"""Backfill exact local drawing fixtures for already-published ECN occurrences.

Default mode is read-only and prints the exact ECN/material pairs eligible for
backfill. ``--execute`` creates the report table if needed, sends only those
allowlisted PDFs through the existing PS4 service, and stores report JSON
without retaining drawing bytes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / "api" / ".env")

from app.drawing_feasibility.service import DrawingFeasibilityService
from app.drawing_feasibility.settings import load_drawing_feasibility_settings
from app.ecn.services.automated_manufacturing_feasibility import (
    AutomatedManufacturingFeasibilityRuntime,
    FixtureDrawingResolver,
)
from app.ecn.services.snapshots import SnapshotService
from app.ecn.settings import load_ecn_settings
from app.persistence.artifact_repository import ArtifactRepository
from app.persistence.ecn_repository import EcnRepository
from app.persistence.hana import create_hana_engine
from app.persistence.manufacturing_feasibility_repository import (
    ManufacturingFeasibilityRepository,
)
from app.persistence.reference_dataset_repository import ReferenceDatasetRepository
from app.persistence.schema import ensure_schema
from app.persistence.table_contracts import PersistenceTableNames, quote_identifier


def _existing_ecn_ids(engine, tables: PersistenceTableNames) -> tuple[str, ...]:
    """Return all stored ECN occurrence IDs without changing their snapshots."""
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                f'SELECT "ECN_ROW_ID" FROM {quote_identifier(tables.ecn)} '
                'ORDER BY "ECN_ROW_ID"'
            )
        ).scalars().all()
    return tuple(str(row) for row in rows)


def _fixture_materials(snapshot: dict, resolver: FixtureDrawingResolver) -> tuple[str, ...]:
    """Select exact fixture mappings only for source-declared technical ECN objects."""
    return tuple(
        sorted(
            {
                str(item["number"])
                for item in snapshot.get("objects", [])
                if item.get("technical")
                and "ecn" in item.get("origins", [])
                and item.get("number")
                and resolver.resolve(str(item["number"])) is not None
            }
        )
    )


def _eligible_pairs(engine, tables: PersistenceTableNames) -> dict[str, tuple[str, ...]]:
    """Build the exact existing-ECN fixture backfill set without persisting snapshots."""
    ecn_repository = EcnRepository(engine)
    snapshots = SnapshotService(
        ecn_repository,
        ArtifactRepository(engine),
        ReferenceDatasetRepository(engine),
        engine,
        tables,
    )
    snapshots._store_plant_labels = lambda _ecn_row_id, _snapshot: None
    resolver = FixtureDrawingResolver()
    return {
        ecn_row_id: materials
        for ecn_row_id in _existing_ecn_ids(engine, tables)
        if (materials := _fixture_materials(snapshots.get(ecn_row_id), resolver))
    }


def _state_counts(engine, tables: PersistenceTableNames) -> dict[str, int]:
    """Return safe aggregate state counts after an executed backfill."""
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                f'SELECT "STATE", COUNT(*) FROM '
                f'{quote_identifier(tables.manufacturing_feasibility_assessment)} '
                'GROUP BY "STATE" ORDER BY "STATE"'
            )
        ).all()
    return {str(state): int(count) for state, count in rows}


async def _run(execute: bool) -> dict[str, object]:
    """Perform a read-only discovery or the explicitly requested controlled backfill."""
    engine = create_hana_engine()
    tables = PersistenceTableNames()
    runtime: AutomatedManufacturingFeasibilityRuntime | None = None
    drawing_service: DrawingFeasibilityService | None = None
    try:
        pairs = _eligible_pairs(engine, tables)
        result: dict[str, object] = {
            "mode": "EXECUTE" if execute else "DRY_RUN",
            "eligible_ecn_count": len(pairs),
            "eligible_assessment_count": sum(len(materials) for materials in pairs.values()),
            "pairs": [
                {"ecn_row_id": ecn_row_id, "materials": list(materials)}
                for ecn_row_id, materials in sorted(pairs.items())
            ],
        }
        if not execute:
            return result

        ensure_schema(engine)
        settings = load_ecn_settings()
        drawing_settings = load_drawing_feasibility_settings(
            model_name=settings.llm_model_name,
            request_timeout_seconds=settings.llm_request_timeout_seconds,
            max_concurrency=settings.llm_max_concurrency,
        )
        drawing_service = DrawingFeasibilityService(drawing_settings)
        runtime = AutomatedManufacturingFeasibilityRuntime(
            drawing_service,
            ManufacturingFeasibilityRepository(engine, tables),
        )
        runtime.schedule(tuple(pairs), pairs)
        await runtime.wait_until_idle()
        result["states"] = _state_counts(engine, tables)
        return result
    finally:
        if runtime is not None:
            await runtime.close()
        elif drawing_service is not None:
            await drawing_service.close()
        engine.dispose()


def main() -> None:
    """Parse explicit execution intent and print safe backfill aggregates as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="send eligible fixture PDFs to SAP Gen AI Hub and persist their reports",
    )
    args = parser.parse_args()
    print(json.dumps(asyncio.run(_run(args.execute)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
