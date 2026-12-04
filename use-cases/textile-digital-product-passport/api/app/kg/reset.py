"""Operator reset of the knowledge-graph DATA held in HANA (settings are kept).

Used to replace the loaded data wholesale, e.g. after the sample exports were anonymized:
reset, then import the new bundle. Two steps, both through ``app.cli reset-kg``:

    PYTHONPATH=api .venv/bin/python -m app.cli reset-kg            # inventory only, deletes nothing
    PYTHONPATH=api .venv/bin/python -m app.cli reset-kg --confirm  # drop graphs + delete data rows

What is removed:
    * every application-owned RDF named graph that exists in the store (IRIs under
      ``KG_BASE_IRI``, including orphaned ones no run row records);
    * all rows of the data tables in ``DATA_TABLES`` (imports, sources, records,
      assertions, revisions, DPP versions, quality and export jobs, agent conversations,
      LLM usage telemetry).

What is kept (``KEPT_TABLES``): schema migrations and the user-edited field policies
(authoritative source and criticality per field ID). Tables are emptied, never dropped, so
the schema contract checked by ``ensure_ready`` stays valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from app.kg.hana_schema import TABLE_SPECS, quote_identifier

# Children before parents, so the order is also valid if foreign keys are added later.
DATA_TABLES: tuple[str, ...] = (
    "DPP_KG_DPP_VERSION_FIELD",
    "DPP_KG_DPP_VERSION",
    "DPP_KG_FIELD_REVISION_ASSERTION",
    "DPP_KG_FIELD_REVISION",
    "DPP_KG_ASSERTION_DERIVATION",
    "DPP_KG_ASSERTION",
    "DPP_KG_VALIDATION",
    "DPP_KG_SOURCE_RECORD",
    "DPP_KG_SOURCE_SNAPSHOT",
    "DPP_KG_FIELD_CONTRACT",
    "DPP_KG_IMPORT_INPUT",
    "DPP_KG_IMPORT_RUN",
    "DPP_KG_QUALITY_JOB",
    "DPP_KG_EXPORT_JOB",
    "DPP_KG_AGENT_MEMORY",
    "DPP_KG_LLM_USAGE",
)
KEPT_TABLES: tuple[str, ...] = (
    "DPP_KG_MIGRATION",
    "DPP_KG_FIELD_AUTHORITY",
    "DPP_KG_CRITICALITY_SETTINGS",
)
# Tables that record the named graphs they created.
GRAPH_IRI_TABLES: tuple[str, ...] = ("DPP_KG_IMPORT_RUN", "DPP_KG_QUALITY_JOB")
GRAPH_IRI_COLUMNS: tuple[str, ...] = ("ONTOLOGY_GRAPH_IRI", "DATA_GRAPH_IRI", "PROVENANCE_GRAPH_IRI")


class ResettableRepository(Protocol):
    """The HanaRepository members the reset needs (a fake in unit tests)."""

    settings: object

    def connection(self): ...  # context manager yielding an hdbcli connection

    def sparql_select(self, query: str) -> list[dict[str, str | None]] | bool: ...

    def drop_graph(self, graph_iri: str, *, ignore_missing: bool = True) -> None: ...


@dataclass(frozen=True)
class ResetInventory:
    """What the reset would remove (or what is left after it).

    Attributes:
        row_counts: rows per table, data tables and kept tables alike.
        graphs: application-owned named graphs that exist in the store, sorted.
        stale_graphs: IRIs recorded by runs/jobs whose graph no longer exists (failed or
            superseded runs). Never dropped: HANA answers DROP GRAPH on a missing graph with
            a permission error, not with "does not exist".
    """

    row_counts: dict[str, int]
    graphs: tuple[str, ...]
    stale_graphs: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        """JSON-friendly summary split into removed and kept tables."""

        return {
            "graphs": list(self.graphs),
            "stale_graphs_not_dropped": len(self.stale_graphs),
            "data_tables": {t: self.row_counts.get(t, 0) for t in DATA_TABLES},
            "kept_tables": {t: self.row_counts.get(t, 0) for t in KEPT_TABLES},
        }


def _namespace(repository: ResettableRepository) -> str:
    """Graph IRI prefix owned by the application (``{KG_BASE_IRI}/``)."""

    return f"{repository.settings.kg_base_iri}/"


def inventory(repository: ResettableRepository) -> ResetInventory:
    """Count rows per table and list the application's named graphs. Read-only.

    Args:
        repository: HANA repository whose schema was bootstrapped (``ensure_ready``).
    Returns:
        ResetInventory with row counts and graph IRIs.
    """

    counts: dict[str, int] = {}
    recorded: set[str] = set()
    with repository.connection() as connection:
        cursor = connection.cursor()
        try:
            for table in (*DATA_TABLES, *KEPT_TABLES):
                cursor.execute(f"SELECT COUNT(*) FROM {quote_identifier(table)}")
                counts[table] = int(cursor.fetchone()[0])
            for table in GRAPH_IRI_TABLES:
                columns = ", ".join(quote_identifier(c) for c in GRAPH_IRI_COLUMNS)
                cursor.execute(f"SELECT {columns} FROM {quote_identifier(table)}")
                recorded.update(iri for row in cursor.fetchall() for iri in row if iri)
        finally:
            cursor.close()
    namespace = _namespace(repository)
    # Graphs that exist, recorded or not (e.g. an ontology graph of an older contract).
    # ponytail: a graph without any triple is not listed; it holds no data, so it is left.
    rows = repository.sparql_select(
        "SELECT DISTINCT ?g WHERE { GRAPH ?g { ?s ?p ?o } "
        f'FILTER(STRSTARTS(STR(?g), "{namespace}")) }}'
    )
    found = {row["g"] for row in rows if row.get("g")} if isinstance(rows, list) else set()
    graphs = sorted(iri for iri in found if iri.startswith(namespace))
    stale = sorted(iri for iri in recorded - found if iri.startswith(namespace))
    return ResetInventory(counts, tuple(graphs), tuple(stale))


def reset(
    repository: ResettableRepository,
    planned: ResetInventory,
    progress: Callable[[str], None] | None = None,
) -> ResetInventory:
    """Drop the planned graphs, then empty every data table in one transaction.

    Graphs go first: if a drop fails, the run/job rows that name the graphs are still there
    and the reset can simply be repeated.

    Args:
        repository: HANA repository.
        planned: inventory returned by :func:`inventory` (the graphs to drop).
        progress: optional callback receiving a label after each graph/table.
    Returns:
        A fresh inventory taken after the reset (data tables should all be 0).
    """

    for graph_iri in planned.graphs:
        repository.drop_graph(graph_iri, ignore_missing=True)
        if progress is not None:
            progress(f"dropped {graph_iri}")
    with repository.connection() as connection:
        cursor = connection.cursor()
        try:
            for table in DATA_TABLES:
                cursor.execute(f"DELETE FROM {quote_identifier(table)}")
                if progress is not None:
                    progress(f"emptied {table}")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()
    return inventory(repository)


def unclassified_tables() -> set[str]:
    """Schema tables that are neither reset nor explicitly kept (must stay empty)."""

    return {spec.name for spec in TABLE_SPECS} - set(DATA_TABLES) - set(KEPT_TABLES)
