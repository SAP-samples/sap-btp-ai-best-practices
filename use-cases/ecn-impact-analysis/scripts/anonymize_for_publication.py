"""Anonymize the source data and the repository before publishing the project.

All customer-specific terms, code patterns and the secret key come from a
private YAML configuration (default ``data/anonymization/terms.yaml``, which
is git-ignored). The generated replacements are persisted next to it in
``mapping.json`` so every run produces the same result. Both files re-identify
the data: never commit or share them.

Requirements (not part of api/requirements.txt):
    pip install openpyxl pyyaml rich pymupdf

Commands (run from the repository root):

    # 1. Write the anonymized data mirror (data/anonymized/) and rewrite the
    #    PDF fixture drawings in place. Also harvests people, suppliers,
    #    material numbers and model families into the private work folder.
    python scripts/anonymize_for_publication.py data

    # 2. Preview every repository change (private review file, nothing written).
    python scripts/anonymize_for_publication.py repo --dry-run

    # 3. Apply the repository rewrite (contents + git mv renames).
    python scripts/anonymize_for_publication.py repo

    # 4. Scan the publishable folders for surviving original terms.
    python scripts/anonymize_for_publication.py scan
    python scripts/anonymize_for_publication.py scan --path api --path data/anonymized

    # Use another configuration file.
    python scripts/anonymize_for_publication.py --config path/to/terms.yaml scan

Exit status of ``scan`` is 1 when anything was found.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from anonymization.config import AnonymizationConfig, load_config  # noqa: E402
from anonymization.datasets import (  # noqa: E402
    anonymize_json_records,
    anonymize_pdf,
    anonymize_workbook,
    select_records,
    workbook_row_count,
)
from anonymization.harvest import HarvestResult, harvest  # noqa: E402
from anonymization.leaks import build_scan_patterns, scan_paths, write_report  # noqa: E402
from anonymization.mapping import MappingStore  # noqa: E402
from anonymization.replacer import TextAnonymizer  # noqa: E402
from anonymization.repository import apply_plan, plan_repository, write_review  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "data" / "anonymization" / "terms.yaml"
DEFAULT_SCAN_PATHS = ("api", "ui/src", "ui/tests", "ui/index.html", "docs", "tests", "scripts", "README.md",
                      "GLOSSARY.md", "manifest.yaml", "deploy.sh", "joule", "data/anonymized")
console = Console()


def _progress() -> Progress:
    """Return the shared rich progress bar layout."""
    return Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                    console=console)


def _harvest_file(config: AnonymizationConfig) -> Path:
    """Private cache of the harvested values (written by ``data``)."""
    return config.work_dir / "harvest.json"


def _load_harvest(config: AnonymizationConfig) -> HarvestResult:
    """Read the harvest cache; ``data`` must have run before."""
    path = _harvest_file(config)
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the 'data' command first.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return HarvestResult(set(raw["people"]), set(raw["suppliers"]), set(raw["numbers"]), set(raw["families"]),
                         dict(raw.get("aliases", {})))


def _mirror_path(config: AnonymizationConfig, anonymizer: TextAnonymizer, relative: str) -> Path:
    """Output path of a source file: same folders, every segment anonymized."""
    parts = [anonymizer.apply_filename(part) for part in PurePosixPath(relative).parts]
    return ROOT / config.datasets.output_root / PurePosixPath(*parts)


def command_data(config: AnonymizationConfig) -> int:
    """Harvest, then write the anonymized workbooks, JSON exports and PDFs."""
    source_root = ROOT / config.datasets.source_root
    workbooks = [source_root / relative for relative in config.datasets.workbooks]
    missing = [str(path) for path in workbooks if not path.exists()]
    if missing:
        raise SystemExit(f"missing source workbooks: {missing}")

    console.print("[bold]Reading JSON exports[/bold]")
    full_records: dict[str, list] = {}
    json_records: dict[str, list] = {}
    for relative, keep in config.datasets.json_exports.items():
        records = json.loads((source_root / relative).read_text(encoding="utf-8-sig"))
        full_records[relative] = records
        json_records[relative] = select_records(records, config.datasets.json_number_key, keep)
        console.print(f"  {relative}: kept {len(json_records[relative])} of {len(records)} records")

    # Harvest from the FULL exports: repository docs quote records that are
    # not published, and their people and model codes must be replaced too.
    console.print("[bold]Harvesting people, suppliers, numbers and model families[/bold]")
    result = harvest(config, full_records, workbooks)
    _harvest_file(config).write_text(json.dumps({
        "people": sorted(result.people), "suppliers": sorted(result.suppliers),
        "numbers": sorted(result.numbers), "families": sorted(result.families),
        "aliases": dict(sorted(result.aliases.items())),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    console.print(f"  people={len(result.people)} suppliers={len(result.suppliers)} "
                  f"numbers={len(result.numbers)} families={len(result.families)}")

    store = MappingStore.load(config.work_dir / "mapping.json")
    anonymizer = TextAnonymizer(config, store, result)
    numbers = frozenset(result.numbers)

    with _progress() as progress:
        for relative, path in zip(config.datasets.workbooks, workbooks):
            target = _mirror_path(config, anonymizer, relative)
            task = progress.add_task(f"workbook {path.name[:40]}", total=workbook_row_count(path))
            report = anonymize_workbook(path, target, anonymizer, numbers, lambda: progress.advance(task),
                                        frozenset(config.datasets.clear_columns))
            progress.console.print(f"  -> {target.relative_to(ROOT)} rows={report.items} changed={report.changed}")
        task = progress.add_task("JSON exports", total=len(json_records))
        for relative, records in json_records.items():
            target = _mirror_path(config, anonymizer, relative)
            report = anonymize_json_records(records, target, anonymizer, source_root / relative)
            progress.console.print(f"  -> {target.relative_to(ROOT)} records={report.items} changed={report.changed}")
            progress.advance(task)
        task = progress.add_task("PDF drawings", total=len(config.datasets.pdfs))
        for relative in config.datasets.pdfs:
            path = ROOT / relative
            report = anonymize_pdf(path, path, anonymizer)
            progress.console.print(f"  -> {relative} (in place; renamed by 'repo') spans changed={report.changed}")
            progress.advance(task)
    store.save()
    console.print(f"[green]Done.[/green] Private mapping: {store.path.relative_to(ROOT)}")
    return 0


def command_repo(config: AnonymizationConfig, dry_run: bool) -> int:
    """Rewrite repository files (or only write the review with ``--dry-run``)."""
    store = MappingStore.load(config.work_dir / "mapping.json")
    anonymizer = TextAnonymizer(config, store, _load_harvest(config))
    with console.status("Computing repository changes"):
        plan = plan_repository(ROOT, config, anonymizer)
    review = config.work_dir / "repository_review.md"
    write_review(plan, review)
    console.print(f"files changed={len(plan.contents)} renames={len(plan.renames)} "
                  f"lines changed={len(plan.changed_lines)}; review: {review.relative_to(ROOT)}")
    if dry_run:
        return 0
    apply_plan(ROOT, plan)
    store.save()
    console.print("[green]Repository rewritten.[/green] Review with: git status && git diff --stat")
    return 0


def command_scan(config: AnonymizationConfig, paths: list[str]) -> int:
    """Scan publishable paths; exit 1 when an original term survived."""
    store = MappingStore.load(config.work_dir / "mapping.json")
    result = _load_harvest(config)
    patterns = build_scan_patterns(config, store, result.numbers)
    targets = [ROOT / p for p in (paths or DEFAULT_SCAN_PATHS) if (ROOT / p).exists()]
    with console.status(f"Scanning {len(targets)} paths with {len(patterns)} patterns"):
        findings = scan_paths(targets, patterns, config.scan_allow)
    report = config.work_dir / "leak_report.md"
    write_report(findings, report)
    by_term: dict[str, int] = {}
    for finding in findings:
        by_term[finding.term] = by_term.get(finding.term, 0) + 1
    console.print(f"findings={len(findings)} report={report.relative_to(ROOT)}")
    for term, count in sorted(by_term.items(), key=lambda item: -item[1])[:30]:
        console.print(f"  {count:6d}  {term}")
    return 1 if findings else 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run one command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="private YAML configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data", help="write data/anonymized and rewrite PDF fixtures")
    repo = commands.add_parser("repo", help="rewrite repository text and rename files")
    repo.add_argument("--dry-run", action="store_true", help="only write the private review file")
    scan = commands.add_parser("scan", help="scan publishable paths for surviving original terms")
    scan.add_argument("--path", action="append", default=[], help="path to scan (repeatable)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "data":
        return command_data(config)
    if args.command == "repo":
        return command_repo(config, args.dry_run)
    return command_scan(config, args.path)


if __name__ == "__main__":
    raise SystemExit(main())
