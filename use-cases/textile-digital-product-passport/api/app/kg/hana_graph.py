"""HANA named-graph loading and read-only SPARQL execution."""

from __future__ import annotations

import json
from typing import Any, Callable

from hdbcli import dbapi
from langchain_hana import HanaRdfGraph
from rdflib import Graph

from app.kg.hana_governance import GovernanceRepository
from app.kg.hana_schema import SPARQL_PROCEDURE

_SPARQL_JSON_ACCEPT_HEADER = "Accept: application/sparql-results+json"


class GraphRepository(GovernanceRepository):
    """Add application-scoped RDF graph and SPARQL operations."""

    def load_graph(
        self,
        graph: Graph,
        graph_iri: str,
        *,
        replace: bool = False,
        progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """Create and load one named graph using bounded RDFLib N-Triples chunks.

        Args:
            graph: RDFLib graph to serialize and insert.
            graph_iri: Application-owned target named graph.
            replace: Whether to drop an existing graph before insertion.
            progress: Optional callback receiving committed and total RDF batches.

        Returns:
            Number of inserted N-Triples lines.
        """

        self._validate_graph_iri(graph_iri)
        with self.connection() as connection:
            if replace:
                self._drop_graph_on_connection(connection, graph_iri, ignore_missing=True)
            self._create_graph_on_connection(connection, graph_iri)
            serialized = graph.serialize(format="nt")
            if isinstance(serialized, bytes):
                serialized = serialized.decode("utf-8")
            lines = [line for line in serialized.splitlines() if line.strip()]
            total_batches = (
                len(lines) + self.settings.sparql_batch_size - 1
            ) // self.settings.sparql_batch_size
            for start in range(0, len(lines), self.settings.sparql_batch_size):
                chunk = "\n".join(
                    lines[start : start + self.settings.sparql_batch_size]
                )
                self._sparql_raw(
                    connection,
                    f"INSERT DATA {{ GRAPH <{graph_iri}> {{\n{chunk}\n}} }}",
                    accept="",
                )
                connection.commit()
                if progress is not None:
                    progress(
                        start // self.settings.sparql_batch_size + 1,
                        total_batches,
                    )
            return len(lines)

    def drop_graph(self, graph_iri: str, *, ignore_missing: bool = True) -> None:
        """Drop one exact named graph owned by this application."""

        self._validate_graph_iri(graph_iri)
        with self.connection() as connection:
            self._drop_graph_on_connection(connection, graph_iri, ignore_missing)

    def sparql_select(self, query: str) -> list[dict[str, str | None]] | bool:
        """Execute a read-only SPARQL query and parse the JSON result."""

        with self.connection() as connection:
            raw, meta = self._sparql_raw(
                connection,
                query,
                accept=_SPARQL_JSON_ACCEPT_HEADER,
                timeout_seconds=self.settings.sparql_timeout_seconds,
            )
        try:
            data = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"SPARQL execution returned non-JSON payload ({meta or 'no headers'})"
            ) from error
        if "boolean" in data:
            return bool(data["boolean"])
        variables = data.get("head", {}).get("vars", [])
        return [
            {
                variable: (
                    binding.get(variable, {}).get("value")
                    if binding.get(variable)
                    else None
                )
                for variable in variables
            }
            for binding in data.get("results", {}).get("bindings", [])
        ]

    def sparql_construct(self, query: str) -> Graph:
        """Load a trusted SPARQL CONSTRUCT through ``HanaRdfGraph``.

        Args:
            query: Server-built read-only CONSTRUCT query.

        Returns:
            RDFLib graph loaded by the standard LangChain HANA adapter.

        Notes:
            Generated SELECT execution remains in :meth:`sparql_select` because
            the application guard has already injected three immutable release
            graphs. Constructing ``HanaRdfGraph`` for every SELECT would also
            reload its ontology and add an unnecessary HANA round trip.
        """

        with self.connection() as connection:
            rdf_graph = HanaRdfGraph(
                connection=connection,
                graph_uri="DEFAULT",
                ontology_query=query,
            )
            return rdf_graph.get_schema

    @staticmethod
    def _sparql_raw(
        connection: dbapi.Connection,
        query: str,
        accept: str,
        timeout_seconds: int | None = None,
    ) -> tuple[str, Any]:
        """Execute SPARQL through HANA's supported system procedure.

        Args:
            connection: Open HANA connection.
            query: SPARQL text.
            accept: Result media type ("" for updates).
            timeout_seconds: Optional statement timeout. Read queries pass
                ``KG_SPARQL_TIMEOUT_SECONDS`` so one expensive generated query
                cannot hold a connection and HANA resources indefinitely
                (finding #42); graph loads and drops pass none.

        Returns:
            The procedure's result payload and response metadata.
        """

        cursor = connection.cursor()
        try:
            if timeout_seconds:
                cursor.setquerytimeout(timeout_seconds)
            result = cursor.callproc(
                SPARQL_PROCEDURE,
                (query, accept, "?", "?"),
            )
            return result[2], result[3] if len(result) > 3 else None
        except dbapi.Error as error:
            message = getattr(error, "errortext", str(error))
            raise RuntimeError(f"SPARQL execution failed: {message}") from error
        finally:
            cursor.close()

    def _create_graph_on_connection(
        self, connection: dbapi.Connection, graph_iri: str
    ) -> None:
        """Create one graph, accepting only the expected already-exists race."""

        try:
            self._sparql_raw(connection, f"CREATE GRAPH <{graph_iri}>", accept="")
            connection.commit()
        except RuntimeError as error:
            if "exist" not in str(error).lower():
                raise

    def _drop_graph_on_connection(
        self,
        connection: dbapi.Connection,
        graph_iri: str,
        ignore_missing: bool,
    ) -> None:
        """Drop one graph and optionally ignore a missing-graph response."""

        try:
            self._sparql_raw(connection, f"DROP GRAPH <{graph_iri}>", accept="")
            connection.commit()
        except RuntimeError as error:
            if not ignore_missing or "exist" not in str(error).lower():
                raise

    def _validate_graph_iri(self, graph_iri: str) -> None:
        """Require a bounded application-owned graph IRI before interpolation."""

        base = self.settings.kg_base_iri
        if (
            not graph_iri
            or len(graph_iri) > 500
            or not (
                graph_iri == base
                or graph_iri.startswith(f"{base}/")
                or graph_iri.startswith(f"{base}#")
            )
            or any(character.isspace() or character in '<>{}"' for character in graph_iri)
        ):
            raise ValueError(f"Graph IRI is outside the configured namespace: {graph_iri!r}")
