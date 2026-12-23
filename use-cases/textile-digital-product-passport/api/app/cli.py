"""Operator CLI for the shared DPP ingestion service.

Examples:
    PYTHONPATH=api .venv/bin/python -m app.cli import --source-root "/exports"
    PYTHONPATH=api .venv/bin/python -m app.cli dry-run --source-root "/exports"
    PYTHONPATH=api .venv/bin/python -m app.cli ingest-quality --pdf "/reports/r.pdf"
    PYTHONPATH=api .venv/bin/python -m app.cli reset-kg            # inventory only
    PYTHONPATH=api .venv/bin/python -m app.cli reset-kg --confirm  # delete KG data
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Sequence

from tqdm import tqdm

from app.config import get_settings
from app.kg.domain import new_id
from app.kg.hana import HanaRepository
from app.kg.mapping import build_import_payload
from app.kg.quality.service import QualityBackend
from app.kg.reset import inventory, reset, unclassified_tables
from app.kg.service import KnowledgeGraphBackend


def _parser() -> argparse.ArgumentParser:
    """Build the small operator command parser."""

    parser = argparse.ArgumentParser(
        description="Run the configured DPP export ingestion pipeline."
    )
    parser.add_argument(
        "command",
        choices=("import", "dry-run", "ingest-quality", "reset-kg"),
        help=(
            "Persist and activate, decode and validate without HANA writes, "
            "extract one quality-report PDF and attach it to the graph, or "
            "list / delete all knowledge-graph data (settings are kept)."
        ),
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="Explicit 3.1 SAMPLE DATA-compatible export bundle directory "
        "(required for import / dry-run).",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        help="Quality-report PDF to ingest (required for ingest-quality).",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="reset-kg only: actually drop the graphs and delete the data rows.",
    )
    return parser


def _reset_kg(confirm: bool) -> int:
    """Print what a knowledge-graph reset removes and, with ``confirm``, do it.

    Args:
        confirm: False prints the inventory only; True drops all application
            graphs and empties the data tables (field policies are kept).

    Returns:
        Process exit code.
    """

    unclassified = unclassified_tables()
    if unclassified:
        raise SystemExit(f"Classify new tables in app.kg.reset first: {sorted(unclassified)}")
    repository = HanaRepository(get_settings())
    repository.ensure_ready()
    planned = inventory(repository)
    print(json.dumps(planned.as_dict(), indent=2))
    if not confirm:
        print("Inventory only: nothing deleted. Re-run with --confirm to reset.")
        return 0
    total = len(planned.graphs) + len(planned.as_dict()["data_tables"])
    with tqdm(total=total, desc="Resetting knowledge graph", unit="step") as progress:

        def report(label: str) -> None:
            """Advance the progress bar after each dropped graph or emptied table."""

            progress.set_postfix_str(label[-60:])
            progress.update(1)

        after = reset(repository, planned, progress=report)
    print(json.dumps(after.as_dict(), indent=2))
    return 0


def _dry_run(source_root: Path) -> int:
    """Decode the approved source root and print bounded validation counts."""

    with tqdm(total=1, desc="Mapping approved exports", unit="bundle") as progress:
        payload = build_import_payload(new_id(), source_root)
        progress.update(1)
    print(
        json.dumps(
            {
                "contract_hash": payload.contract_hash,
                "field_contracts": len(payload.field_contracts),
                "sources": len(payload.snapshots),
                "records": len(payload.records),
                "assertions": len(payload.assertions),
                "validation_findings": len(payload.findings),
            },
            indent=2,
        )
    )
    return 0


def _run_import(source_root: Path) -> int:
    """Bootstrap HANA and import one explicitly selected export bundle.

    Args:
        source_root: Local bundle root containing the contract and source groups.

    Returns:
        Process exit code.
    """

    settings = get_settings()
    resolved_root = source_root.expanduser().resolve()
    repository = HanaRepository(settings)
    repository.ensure_ready()
    backend = KnowledgeGraphBackend(settings, repository)
    interrupted = repository.requeue_interrupted_imports()
    if len(interrupted) > 1:
        raise RuntimeError(
            "Multiple interrupted imports were found; start the API once to "
            f"recover them safely: {', '.join(interrupted)}"
        )
    if interrupted:
        import_id = interrupted[0]
        original_root = Path(
            repository.get_import_input(import_id)["source_root"]
        ).resolve()
        if original_root != resolved_root:
            raise RuntimeError(
                f"Interrupted import {import_id} uses {original_root}; rerun with "
                "that --source-root to resume it safely"
            )
        print(f"Resuming interrupted import {import_id}")
        job = backend.get_import(import_id)
    else:
        job = backend.create_import(
            source_root=resolved_root,
            input_kind="filesystem",
            adapter="exports",
        )
    with tqdm(total=5, desc="DPP import", unit="stage") as progress:

        def report(current: int, total: int, label: str) -> None:
            """Update the progress bar from the orchestration callback."""

            progress.total = total
            progress.set_description(label)
            progress.update(max(0, current - progress.n))

        backend.run_import(job["import_id"], progress=report)
    print(json.dumps(backend.get_import(job["import_id"]), indent=2, default=str))
    return 0


def _ingest_quality(pdf_path: Path) -> int:
    """Extract one quality-report PDF and attach it to the knowledge graph.

    The operator's PDF is read in place and never deleted
    (``owns_staged_file=False``).

    Args:
        pdf_path: Local quality-report PDF path.

    Returns:
        Process exit code.
    """

    if not pdf_path.is_file():
        raise SystemExit(f"PDF not found: {pdf_path}")

    from app.integrations.ai_core import create_async_openai_client

    settings = get_settings()
    repository = HanaRepository(settings)
    repository.ensure_ready()

    async def run_and_close() -> dict:
        """Run the sync worker off-loop and close its client on the owning loop."""

        llm_client = create_async_openai_client()
        backend = QualityBackend(settings, repository, llm_client)
        job = backend.create_quality_job(
            pdf_filename=pdf_path.name,
            pdf_sha256=hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
            mime_type="application/pdf",
        )
        with tqdm(total=6, desc="Quality ingest", unit="stage") as progress:

            def report(current: int, total: int, label: str) -> None:
                """Update the progress bar from the orchestration callback."""

                progress.total = total
                progress.set_description(label)
                progress.update(max(0, current - progress.n))

            try:
                await asyncio.to_thread(
                    backend.run_quality_job,
                    job["job_id"],
                    staged_pdf_path=pdf_path,
                    progress=report,
                    owns_staged_file=False,
                )
            finally:
                await llm_client.close()
        return backend.get_quality_job(job["job_id"])

    print(json.dumps(asyncio.run(run_and_close()), indent=2, default=str))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested operator command and return a process exit code."""

    args = _parser().parse_args(argv)
    if args.command == "dry-run":
        if args.source_root is None:
            raise SystemExit("dry-run requires --source-root")
        return _dry_run(args.source_root.expanduser().resolve())
    if args.command == "ingest-quality":
        if args.pdf is None:
            raise SystemExit("ingest-quality requires --pdf")
        return _ingest_quality(args.pdf.expanduser().resolve())
    if args.command == "reset-kg":
        return _reset_kg(args.confirm)
    if args.source_root is None:
        raise SystemExit("import requires --source-root")
    return _run_import(args.source_root)


if __name__ == "__main__":
    raise SystemExit(main())
