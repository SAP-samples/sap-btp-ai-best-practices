"""Shared ingestion, publication, projection, and graph-read orchestration."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import unquote

from app.config import Settings
from app.kg.domain import (
    FieldAssertion,
    FieldContract,
    FieldRevision,
    FindingSeverity,
    GovernanceStatus,
    ImportPayload,
    ImportStatus,
    ViewKind,
    new_id,
    utc_now,
)
from app.kg.governance import (
    publication_model_facts,
    Publication as _Publication,
    RevisionKey,
    belongs_to_model as _belongs_to_model,
    digest as _digest,
    model_ids as _model_ids,
    patch_version as _patch_version,
    publication_assertions,
    publication_pins,
    select_assertions as _select_assertions,
)
from app.kg.graph_projection import build_rdf_graphs, graph_iris as build_graph_iris
from app.kg.field_values import (
    latest_provenance_assertions,
    project_assertion_values,
)
from app.kg.hana import HanaRepository
from app.kg.job_errors import UploadUnavailableError, public_error_message
from app.kg.mapping import build_import_payload
from app.kg.read_service import KnowledgeGraphReadService
from app.kg.related_queries import (
    RELATED_MATCHES,
    build_related_coverage_query,
    build_related_product_query,
    validate_related_dimensions,
)
from app.kg.rdf import (
    build_ontology_graph,
    build_planner_schema_query,
    guard_select_query,
    serialize_planner_schema,
)
from app.kg.uploads import cleanup_staged_upload

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]
_INTERNAL_EVIDENCE_IRI_PARTS = (":field-assertion:", ":field-revision:")


def _business_evidence(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Remove internal assertion identities and collapse equal business rows.

    Args:
        rows: Raw SPARQL result bindings.

    Returns:
        Stable first-seen rows at business-fact grain.
    """

    result: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for row in rows:
        compact = {
            key: value
            for key, value in row.items()
            if not (
                isinstance(value, str)
                and any(part in value for part in _INTERNAL_EVIDENCE_IRI_PARTS)
            )
        }
        fingerprint = tuple(
            sorted((key, repr(value)) for key, value in compact.items())
        )
        if fingerprint not in seen:
            seen.add(fingerprint)
            result.append(compact)
    return result


def _source_descriptors(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return unique source-system, URI, and locator bindings from evidence.

    Args:
        rows: Business-grain SPARQL result bindings.

    Returns:
        Unique first-seen source descriptors without copied business columns.
    """

    result: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for row in rows:
        source = {
            key: value
            for key, value in row.items()
            if value is not None
            and key.lower().endswith(("sourcesystem", "sourceuri", "locator"))
        }
        fingerprint = tuple(sorted((key, repr(value)) for key, value in source.items()))
        if source and fingerprint not in seen:
            seen.add(fingerprint)
            result.append(source)
    return result


class KnowledgeGraphBackend:
    """Coordinate the full DPP backend through one reusable service."""

    def __init__(
        self,
        settings: Settings,
        repository: HanaRepository,
    ) -> None:
        """Initialize the service with HANA and source access.

        Args:
            settings: Server-owned application settings.
            repository: Bootstrapped HANA repository.
        """

        self.settings = settings
        self.repository = repository
        # ponytail: one process-wide lock matches the single-instance POC;
        # replace it with a leased worker only when horizontal scaling begins.
        self._import_lock = threading.Lock()
        self._planner_schema_lock = threading.Lock()
        self._planner_schema_cache: dict[str, str] = {}
        self.reads = KnowledgeGraphReadService(self)

    def _planner_schema(self, ontology_graph_iri: str) -> str:
        """Return the cached lean schema for one active ontology graph.

        Args:
            ontology_graph_iri: Active ontology graph selected by the release.

        Returns:
            Prefix-normalized structural Turtle plus the compact DPP field catalog.
        """

        cached = self._planner_schema_cache.get(ontology_graph_iri)
        if cached is not None:
            return cached
        with self._planner_schema_lock:
            cached = self._planner_schema_cache.get(ontology_graph_iri)
            if cached is not None:
                return cached
            graph = self.repository.sparql_construct(
                build_planner_schema_query(ontology_graph_iri)
            )
            schema = serialize_planner_schema(graph)
            self._planner_schema_cache[ontology_graph_iri] = schema
            return schema

    def active_query_context(
        self,
        active_release: Mapping[str, Any],
    ) -> tuple[tuple[str, ...], str]:
        """Build the shared graph scope and planner schema for KG questions.

        Args:
            active_release: Active DPP release row containing its ontology, data,
                and provenance graph IRIs.

        Returns:
            Immutable active graph IRIs plus the combined lean DPP and quality
            ontology schemas used by both question-answering routes.
        """

        active_graphs = list(self.active_graph_scope(active_release))
        ontology_graphs = [str(active_release["ontology_graph_iri"])]
        for ontology_iri, data_iri, provenance_iri in (
            self.repository.active_quality_graphs()
        ):
            ontology_iri = str(ontology_iri)
            if ontology_iri not in ontology_graphs:
                ontology_graphs.append(ontology_iri)
        planner_schema = "\n\n".join(
            self._planner_schema(ontology_iri)
            for ontology_iri in ontology_graphs
        )
        return tuple(active_graphs), planner_schema

    def active_graph_scope(
        self,
        active_release: Mapping[str, Any],
    ) -> tuple[str, ...]:
        """Return core and active quality graph IRIs without building a schema.

        Args:
            active_release: Active DPP release row containing the three core
                graph IRIs.

        Returns:
            Stable, deduplicated graph scope used by fixed reads and guards.
        """

        active_graphs = [
            str(active_release["ontology_graph_iri"]),
            str(active_release["data_graph_iri"]),
            str(active_release["provenance_graph_iri"]),
        ]
        for graph_triple in self.repository.active_quality_graphs():
            for graph_iri in graph_triple:
                value = str(graph_iri)
                if value not in active_graphs:
                    active_graphs.append(value)
        return tuple(active_graphs)

    def create_import(
        self,
        *,
        source_root: Path,
        input_kind: str,
        adapter: str,
        import_id: str | None = None,
        manifest: Sequence[dict[str, Any]] = (),
        requested_by: str | None = None,
    ) -> dict[str, Any]:
        """Create one queued import bound to an explicit server-side input.

        Args:
            source_root: Validated bundle root available to the worker.
            input_kind: ``multipart`` for HTTP staging or ``filesystem`` for CLI.
            adapter: Durable transport identifier used for idempotency.
            import_id: Optional preallocated UUID used by multipart staging.
            manifest: File metadata retained for upload governance.
            requested_by: User id that requested the job (XSUAA logon name,
                ``local-developer``, ``public`` or ``cli``); used for the
                owner check on reads and for audit attribution.

        Returns:
            Persisted queued import job.
        """

        resolved = source_root.expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError(f"Import source root is not a directory: {resolved}")
        return self.repository.create_import(
            import_id or new_id(),
            adapter,
            input_kind=input_kind,
            source_root=str(resolved),
            manifest=manifest,
            requested_by=requested_by,
        )

    def get_import(self, import_id: str) -> dict[str, Any]:
        """Return one durable import job for UI polling."""

        return self.repository.get_import(import_id)

    def run_import(
        self,
        import_id: str,
        progress: ProgressCallback | None = None,
    ) -> None:
        """Run one queued import through mapping, validation, and activation.

        Args:
            import_id: Queued import identifier.
            progress: Optional CLI progress callback.
        """

        if not self.repository.claim_import(import_id):
            return
        callback = progress or (lambda _current, _total, _label: None)
        payload: ImportPayload | None = None
        release_graph_iris: tuple[str, str, str] | None = None
        input_kind: str | None = None
        terminal = False
        with self._import_lock:
            try:
                job = self.repository.get_import(import_id)
                import_input = self.repository.get_import_input(import_id)
                input_kind = import_input["input_kind"]
                source_root = Path(import_input["source_root"])
                if not source_root.is_dir():
                    raise UploadUnavailableError(
                        "Import files are unavailable after restart; upload the "
                        "source bundle again"
                    )
                self.repository.clear_import_staging(import_id)
                callback(0, 5, "Decoding approved exports")
                recorded_at = self.repository.current_timestamp()
                payload = build_import_payload(
                    import_id,
                    source_root,
                    recorded_at=recorded_at,
                )
                self.repository.update_import_progress(import_id, 1, 5)
                callback(1, 5, "Validating source receipts")

                exact_rerun = self.repository.find_exact_rerun(
                    job["adapter"],
                    payload.contract_hash,
                    payload.snapshots,
                )
                if exact_rerun:
                    self.repository.complete_import(
                        import_id,
                        ImportStatus.NO_CHANGE,
                        contract_hash=payload.contract_hash,
                        dataset_hash=payload.dataset_hash,
                        source_count=len(payload.snapshots),
                        record_count=len(payload.records),
                        assertion_count=len(payload.assertions),
                    )
                    callback(5, 5, f"No change from {exact_rerun}")
                    terminal = True
                    return

                has_errors = any(
                    finding.severity is FindingSeverity.ERROR
                    for finding in payload.findings
                )
                if has_errors:
                    self.repository.persist_payload(payload)
                    self.repository.complete_import(
                        import_id,
                        ImportStatus.REJECTED,
                        contract_hash=payload.contract_hash,
                        dataset_hash=payload.dataset_hash,
                        source_count=len(payload.snapshots),
                        record_count=len(payload.records),
                        assertion_count=len(payload.assertions),
                        error_message="Import validation produced blocking findings",
                    )
                    callback(5, 5, "Rejected by validation")
                    terminal = True
                    return

                contracts = {item.field_id: item for item in payload.field_contracts}
                snapshot_by_id = {
                    item.snapshot_id: item for item in payload.snapshots
                }
                callback(1, 5, "Resolving governed field revisions")
                selected, revision_ids, attachments = self._resolve_revisions(
                    payload.assertions,
                    contracts,
                    snapshot_by_id,
                    payload,
                )
                publications = self._plan_publications(
                    payload,
                    selected,
                    revision_ids,
                )
                if publications:
                    generated = [
                        assertion
                        for publication in publications
                        for assertion in publication_assertions(
                            import_id,
                            publication,
                            contracts,
                            recorded_at=recorded_at,
                        )
                    ]
                    payload.assertions.extend(generated)
                    generated_selected, generated_ids, generated_attachments = (
                        self._resolve_revisions(
                            generated,
                            contracts,
                            snapshot_by_id,
                            payload,
                        )
                    )
                    selected.update(generated_selected)
                    revision_ids.update(generated_ids)
                    attachments.extend(generated_attachments)

                for publication in publications:
                    publication.revisions = publication_pins(
                        publication.model_id,
                        revision_ids,
                    )

                callback(
                    1,
                    5,
                    "Persisting "
                    f"{len(payload.records):,} records and "
                    f"{len(payload.assertions):,} assertions",
                )
                staged = ImportPayload(
                    import_id=payload.import_id,
                    contract_hash=payload.contract_hash,
                    dataset_hash=payload.dataset_hash,
                    field_contracts=payload.field_contracts,
                    snapshots=payload.snapshots,
                    records=payload.records,
                    assertions=payload.assertions,
                    revisions=[],
                    findings=payload.findings,
                )
                self.repository.persist_payload(staged)
                self.repository.update_import_progress(import_id, 2, 5)
                callback(2, 5, "Building versioned RDF graphs")

                release_graph_iris = build_graph_iris(
                    self.settings.kg_base_iri,
                    import_id,
                    payload.contract_hash,
                )
                ontology_graph = build_ontology_graph(
                    payload.field_contracts,
                    contract_hash=payload.contract_hash,
                )
                data_graph, provenance_graph = build_rdf_graphs(
                    payload,
                    selected,
                    attachments,
                )
                self.repository.load_graph(
                    ontology_graph,
                    release_graph_iris[0],
                    replace=False,
                    progress=lambda current, total: callback(
                        2,
                        5,
                        f"Loading ontology graph batch {current}/{total}",
                    ),
                )
                self.repository.update_import_progress(import_id, 3, 5)
                callback(3, 5, "Loading data graph")
                # Import graph IRIs are immutable and import-specific. Reusing
                # an interrupted ID can safely reinsert RDF set members without
                # requiring the runtime user to hold DROP GRAPH permission.
                self.repository.load_graph(
                    data_graph,
                    release_graph_iris[1],
                    replace=False,
                    progress=lambda current, total: callback(
                        3,
                        5,
                        f"Loading data graph batch {current}/{total}",
                    ),
                )
                self.repository.update_import_progress(import_id, 4, 5)
                callback(4, 5, "Activating governed release")
                self.repository.load_graph(
                    provenance_graph,
                    release_graph_iris[2],
                    replace=False,
                    progress=lambda current, total: callback(
                        4,
                        5,
                        f"Loading provenance graph batch {current}/{total}",
                    ),
                )
                self.repository.activate_import(
                    import_id,
                    contract_hash=payload.contract_hash,
                    dataset_hash=payload.dataset_hash,
                    source_count=len(payload.snapshots),
                    record_count=len(payload.records),
                    assertion_count=len(payload.assertions),
                    graph_iris=release_graph_iris,
                    revisions=payload.revisions,
                    revision_attachments=attachments,
                    dpp_versions=[
                        {
                            "version_id": item.version_id,
                            "dpp_uuid": item.dpp_uuid,
                            "model_id": item.model_id,
                            "version": item.version,
                            "contract_hash": item.contract_hash,
                            "projection_hash": item.projection_hash,
                            "issued_at": item.issued_at,
                            "updated_at": item.updated_at,
                            "revisions": item.revisions,
                        }
                        for item in publications
                    ],
                )
                self.reads.clear_portfolio_cache()
                callback(5, 5, "Import active")
                terminal = True
            except Exception as error:
                logger.exception("Import %s failed", import_id)
                try:
                    self.repository.complete_import(
                        import_id,
                        ImportStatus.FAILED,
                        contract_hash=payload.contract_hash if payload else None,
                        dataset_hash=payload.dataset_hash if payload else None,
                        source_count=len(payload.snapshots) if payload else 0,
                        record_count=len(payload.records) if payload else 0,
                        assertion_count=len(payload.assertions) if payload else 0,
                        graph_iris=release_graph_iris,
                        error_message=public_error_message(error, "Import"),
                    )
                    terminal = True
                except Exception:
                    logger.exception("Could not persist failure for import %s", import_id)
                raise
            finally:
                if terminal and input_kind == "multipart":
                    try:
                        cleanup_staged_upload(import_id)
                    except Exception:
                        logger.exception(
                            "Could not clean multipart staging for import %s",
                            import_id,
                        )

    def _resolve_revisions(
        self,
        assertions: Sequence[FieldAssertion],
        contracts: Mapping[str, FieldContract],
        snapshots: Mapping[str, Any],
        payload: ImportPayload,
    ) -> tuple[
        dict[RevisionKey, list[FieldAssertion]],
        dict[RevisionKey, str],
        list[tuple[str, Sequence[str]]],
    ]:
        """Resolve new revisions and same-value provenance memberships."""

        grouped: dict[RevisionKey, list[FieldAssertion]] = defaultdict(list)
        for assertion in assertions:
            if assertion.governance is GovernanceStatus.APPROVED:
                grouped[
                    (assertion.subject_id, assertion.field_id, assertion.view.value)
                ].append(assertion)

        selected: dict[RevisionKey, list[FieldAssertion]] = {}
        revision_ids: dict[RevisionKey, str] = {}
        attachments: list[tuple[str, Sequence[str]]] = []
        latest_by_key = self.repository.latest_revisions(tuple(grouped))
        for key in sorted(grouped):
            subject_id, field_id, view = key
            chosen = _select_assertions(grouped[key], contracts[field_id], snapshots)
            if not chosen:
                continue
            selected[key] = chosen
            value_set_hash = _digest(sorted({item.value_hash for item in chosen}))
            latest = latest_by_key.get(key)
            assertion_ids = tuple(item.assertion_id for item in chosen)
            if latest and latest["value_set_hash"] == value_set_hash:
                revision_ids[key] = latest["revision_id"]
                attachments.append((latest["revision_id"], assertion_ids))
                continue
            revision = FieldRevision(
                revision_id=new_id(),
                subject_id=subject_id,
                field_id=field_id,
                view=ViewKind(view),
                revision_number=(latest["revision_number"] + 1 if latest else 1),
                value_set_hash=value_set_hash,
                governance=GovernanceStatus.APPROVED,
                assertion_ids=assertion_ids,
                created_at=utc_now(),
                # Ordinary observations create history without claiming an
                # explicit correction relationship.
                supersedes_revision_id=None,
            )
            payload.revisions.append(revision)
            revision_ids[key] = revision.revision_id
        return selected, revision_ids, attachments

    def _plan_publications(
        self,
        payload: ImportPayload,
        selected: Mapping[RevisionKey, Sequence[FieldAssertion]],
        revision_ids: Mapping[RevisionKey, str],
    ) -> list[_Publication]:
        """Create DPP versions only for changed projections or contracts."""

        now = utc_now()
        publications: list[_Publication] = []
        models = _model_ids(payload.assertions)
        latest_by_model = self.repository.latest_dpp_versions(models)
        for model_id in models:
            projection = sorted(
                (
                    subject,
                    field_id,
                    view,
                    _digest(sorted({item.value_hash for item in assertions})),
                )
                for (subject, field_id, view), assertions in selected.items()
                if _belongs_to_model(subject, model_id)
                and field_id not in {"F001", "F002", "F003", "F004"}
            )
            projection.extend(
                (model_id, field_id, view.value, _digest(value))
                for field_id, value in publication_model_facts()
                for view in ViewKind
            )
            projection.sort()
            projection_hash = _digest(projection)
            latest = latest_by_model.get(model_id)
            if (
                latest
                and latest["projection_hash"] == projection_hash
                and latest["contract_hash"] == payload.contract_hash
            ):
                continue
            publications.append(
                _Publication(
                    version_id=new_id(),
                    dpp_uuid=latest["dpp_uuid"] if latest else new_id(),
                    model_id=model_id,
                    version=_patch_version(latest["version"]) if latest else "1.0.0",
                    contract_hash=payload.contract_hash,
                    projection_hash=projection_hash,
                    issued_at=latest["issued_at"] if latest else now,
                    updated_at=now,
                    revisions=publication_pins(model_id, revision_ids),
                )
            )
        return publications

    def get_dpp(
        self,
        *,
        model_id: str,
        view: str,
        variant_id: str | None,
        as_of: datetime | None,
        include_contract_meta: bool = False,
        projection_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return all 96 contract fields and their temporal selected values.

        Args:
            model_id: Product model identifier.
            view: Evidence-selection view.
            variant_id: Optional exact product variant.
            as_of: Optional historical cutoff.
            include_contract_meta: Include readiness metadata already loaded with
                the contract, avoiding a second HANA query.
            projection_context: Internal preloaded release/version/contract and
                evidence rows used by multi-view reads to avoid repeated HANA
                calls. Public callers leave this unset.

        Returns:
            Versioned DPP projection with public values and evidence details.

        Raises:
            ValueError: ``variant_id`` is not a variant of ``model_id``.
            KeyError: No active release or no DPP for the model.
        """

        # A variant of another model would mix that product's data in (finding #7).
        if variant_id is not None and (
            variant_id == model_id or not _belongs_to_model(variant_id, model_id)
        ):
            raise ValueError("Variant identifier does not belong to the requested model")
        if projection_context is None:
            active = self.repository.get_release(as_of=as_of)
            if active is None:
                raise KeyError(model_id)
            dpp_version = self.repository.latest_dpp_version(model_id, as_of=as_of)
            if dpp_version is None:
                raise KeyError(model_id)
            contracts = self.repository.get_contracts(dpp_version["contract_hash"])
            projection_rows = self.repository.get_dpp_field_projections(
                dpp_version["dpp_version_id"],
                model_id,
                view,
                as_of=as_of,
                variant_id=variant_id,
            )
            candidate_rows = self.repository.get_candidate_assertions(
                active["import_id"],
                model_id,
                view,
                variant_id=variant_id,
                as_of=as_of,
            )
        else:
            active = projection_context["active"]
            dpp_version = projection_context["dpp_version"]
            contracts = projection_context["contracts"]
            projection_rows = projection_context.get("projections", [])
            candidate_rows = projection_context.get("candidates", [])
        if len(contracts) != 96:
            raise RuntimeError("Active DPP contract does not contain 96 fields")
        projections = {
            item["field_id"]: item
            for item in projection_rows
        }
        candidates_by_field: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for candidate in candidate_rows:
            assertion = dict(candidate)
            assertion["derivations"] = [
                {"input_assertion_id": identifier}
                for identifier in assertion.pop(
                    "derivation_input_assertion_ids",
                    [],
                )
            ]
            candidates_by_field[assertion["field_id"]].append(assertion)
        published_by_revision = {
            item["revision_id"]: item["published_at"]
            for item in dpp_version.get("field_revisions", [])
        }
        fields = []
        metadata_values = {
            "F001": dpp_version["dpp_uuid"],
            "F002": dpp_version["version"],
            "F003": dpp_version["issued_at"],
            "F004": dpp_version["updated_at"],
        }
        for contract in contracts:
            field_id = contract["field_id"]
            projection = projections.get(field_id)
            contract_meta = (
                {
                    "poc_disposition": contract.get("poc_disposition"),
                    "obligation": contract.get("obligation"),
                    "raw_contract": contract.get("raw_contract", {}),
                }
                if include_contract_meta
                else {}
            )
            if field_id in metadata_values:
                value = metadata_values[field_id]
                fields.append(
                    {
                        "field_id": field_id,
                        "name": contract["field_name"],
                        "value": value,
                        "unit": contract["unit"],
                        "governance_status": "APPROVED",
                        "value_status": "AVAILABLE",
                        "recorded_at": dpp_version["updated_at"],
                        "published_at": dpp_version["updated_at"],
                        "provenance": [],
                        **contract_meta,
                    }
                )
                continue
            if projection is None:
                candidates = candidates_by_field.get(field_id, [])
                governance = (
                    "REJECTED"
                    if candidates
                    and all(
                        item["governance_status"] == "REJECTED"
                        for item in candidates
                    )
                    else "CANDIDATE"
                )
                candidate_value, candidate_details, _ = project_assertion_values(
                    field_id,
                    candidates,
                    contract.get("cardinality"),
                )
                fields.append(
                    {
                        "field_id": field_id,
                        "name": contract["field_name"],
                        "value": None,
                        "unit": contract["unit"],
                        "governance_status": governance,
                        "value_status": governance if candidates else "MISSING",
                        "candidate_value": candidate_value,
                        "details": candidate_details,
                        "provenance": [
                            {
                                "source_snapshot_id": item["source"][
                                    "snapshot_id"
                                ],
                                "source_record_id": item["source"]["record_id"],
                                "source_kind": item["source"]["source_kind"],
                                "locator": item["source"]["record_locator"]
                                or item["source"]["locator"],
                                "observed_at": item["observed_at"],
                                "recorded_at": item["recorded_at"],
                            }
                            for item in candidates
                        ],
                        "candidates": candidates,
                        **contract_meta,
                    }
                )
                continue
            assertions = projection["assertions"]
            provenance_assertions = latest_provenance_assertions(assertions)
            value, details, conflict = project_assertion_values(
                field_id,
                assertions,
                contract.get("cardinality"),
            )
            raw_values = []
            for assertion in assertions:
                if assertion["raw_value"] not in raw_values:
                    raw_values.append(assertion["raw_value"])
            fields.append(
                {
                    "field_id": field_id,
                    "name": contract["field_name"],
                    "value": value,
                    "details": details,
                    "raw_value": raw_values[0]
                    if len(raw_values) == 1
                    else raw_values,
                    "unit": assertions[0]["unit"] if assertions else contract["unit"],
                    "field_revision": projection["revision_number"],
                    "governance_status": projection["governance_status"],
                    "value_status": (
                        "CONFLICT"
                        if conflict
                        else "AVAILABLE"
                        if value is not None
                        else "CANDIDATE"
                    ),
                    "observed_at": max(
                        (
                            assertion["observed_at"]
                            for assertion in assertions
                            if assertion["observed_at"] is not None
                        ),
                        default=None,
                    ),
                    "recorded_at": max(
                        assertion["recorded_at"] for assertion in assertions
                    ),
                    "published_at": projection.get("published_at")
                    or published_by_revision.get(projection["revision_id"]),
                    "provenance": [
                        {
                            "source_snapshot_id": assertion["source"][
                                "snapshot_id"
                            ],
                            "source_record_id": assertion["source"]["record_id"],
                            "source_kind": assertion["source"]["source_kind"],
                            "locator": assertion["source"]["record_locator"]
                            or assertion["source"]["locator"],
                            "observed_at": assertion["observed_at"],
                            "recorded_at": assertion["recorded_at"],
                        }
                        for assertion in provenance_assertions
                    ],
                    "candidates": candidates_by_field.get(field_id, []),
                    **contract_meta,
                }
            )
        return {
            "model_id": model_id,
            "variant_id": variant_id,
            "view": view,
            "as_of": as_of,
            "dpp_uuid": dpp_version["dpp_uuid"],
            "version": dpp_version["version"],
            "contract_hash": dpp_version["contract_hash"],
            "issued_at": dpp_version["issued_at"],
            "updated_at": dpp_version["updated_at"],
            "fields": fields,
        }

    def get_dpp_views(
        self,
        *,
        model_id: str,
        views: Sequence[str],
        variant_id: str | None,
        as_of: datetime | None,
        include_contract_meta: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Return several DPP evidence projections with shared HANA reads.

        Args:
            model_id: Exact 13-digit product model.
            views: Evidence views to project together.
            variant_id: Optional exact 16-digit variant.
            as_of: Optional historical cutoff.
            include_contract_meta: Include readiness policy metadata.

        Returns:
            Complete DPP projections keyed by evidence view.

        Raises:
            KeyError: If no active release or model publication exists.
        """

        requested_views = tuple(dict.fromkeys(str(view) for view in views))
        active = self.repository.get_release(as_of=as_of)
        if active is None:
            raise KeyError(model_id)
        dpp_version = self.repository.latest_dpp_version(model_id, as_of=as_of)
        if dpp_version is None:
            raise KeyError(model_id)
        contracts = self.repository.get_contracts(dpp_version["contract_hash"])
        projections_by_view = self.repository.get_dpp_field_projections_for_views(
            dpp_version["dpp_version_id"],
            model_id,
            requested_views,
            variant_id=variant_id,
            as_of=as_of,
        )
        candidates_by_view = self.repository.get_candidate_assertions_for_views(
            active["import_id"],
            model_id,
            requested_views,
            variant_id=variant_id,
            as_of=as_of,
        )
        return {
            view: self.get_dpp(
                model_id=model_id,
                view=view,
                variant_id=variant_id,
                as_of=as_of,
                include_contract_meta=include_contract_meta,
                projection_context={
                    "active": active,
                    "dpp_version": dpp_version,
                    "contracts": contracts,
                    "projections": projections_by_view.get(view, []),
                    "candidates": candidates_by_view.get(view, []),
                },
            )
            for view in requested_views
        }

    def get_field_history(
        self,
        *,
        model_id: str,
        field_id: str,
        view: str,
    ) -> dict[str, Any]:
        """Return chronological governed field revisions and derivations."""

        active = self.repository.get_active_release()
        if active is None or self.repository.latest_dpp_version(model_id) is None:
            raise KeyError(model_id)
        contracts = {
            item["field_id"]
            for item in self.repository.get_contracts(active["contract_hash"])
        }
        if field_id not in contracts:
            raise KeyError(field_id)
        revisions = self.repository.get_field_history(model_id, field_id, view)
        for revision in revisions:
            for assertion in revision["assertions"]:
                assertion["derivations"] = [
                    {"input_assertion_id": identifier}
                    for identifier in assertion.pop(
                        "derivation_input_assertion_ids",
                        [],
                    )
                ]
        unrevisioned = [
            assertion
            for assertion in self.repository.get_candidate_assertions(
                None,
                model_id,
                view,
            )
            if assertion["field_id"] == field_id
        ]
        for assertion in unrevisioned:
            assertion["derivations"] = [
                {"input_assertion_id": identifier}
                for identifier in assertion.pop(
                    "derivation_input_assertion_ids",
                    [],
                )
            ]
        return {
            "model_id": model_id,
            "field_id": field_id,
            "view": view,
            "revisions": revisions,
            "unrevisioned_assertions": unrevisioned,
        }

    def get_related(
        self, *, model_id: str, dimensions: Sequence[str] | None = None
    ) -> dict[str, Any]:
        """Return current models sharing business keys, with coverage and caps.

        Args:
            model_id: Published focus model identifier.
            dimensions: Optional subset of related-product dimensions.

        Returns:
            Ranked distinct models, literal matching evidence, current-view
            coverage, and warnings distinguishing missing data from truncation.
        """

        selected_dimensions = validate_related_dimensions(dimensions)
        if self.repository.latest_dpp_version(model_id) is None:
            raise KeyError(model_id)
        active = self.repository.get_active_release()
        if active is None:
            raise KeyError(model_id)
        # Pin core graphs once; F056 values live in provenance assertions.
        graph_scope = [active[key] for key in (
            "ontology_graph_iri", "data_graph_iri", "provenance_graph_iri"
        )]
        cap = min(self.settings.sparql_row_limit, 100)
        coverage_query = guard_select_query(
            build_related_coverage_query(model_id, selected_dimensions),
            active_graphs=graph_scope,
            allowed_graphs=graph_scope,
            max_limit=cap,
        )
        coverage_rows = self.repository.sparql_select(coverage_query)
        complete = len(coverage_rows) < cap
        warnings: list[str] = []
        coverage: dict[str, dict[str, int]] = {}
        total_models: int | None = None
        if complete:
            total_models = sum(int(row["modelCount"]) for row in coverage_rows
                               if row["dimension"] == "portfolio")
            for dimension in selected_dimensions:
                groups = [row for row in coverage_rows if row["dimension"] == dimension]
                model_count = sum(int(row["modelCount"]) for row in groups)
                source_keys = sum(int(row["keyCount"]) for row in groups
                                  if str(row["isSource"]).lower() == "true")
                coverage[dimension] = {
                    "source_key_count": source_keys,
                    "models_with_key": model_count,
                    "models_without_key": total_models - model_count,
                }
                if not source_keys:
                    warnings.append(
                        f"No recorded current {dimension} key for the focus; "
                        "matching on this dimension is unknown."
                    )
        else:
            warnings.append(
                "The related-product coverage query reached the server row cap; "
                "portfolio and coverage counts could not be verified."
            )
        related: dict[str, dict[str, Any]] = {}
        for dimension in selected_dimensions:
            if coverage and not coverage[dimension]["source_key_count"]:
                continue
            query = guard_select_query(
                build_related_product_query(model_id, dimension),
                active_graphs=graph_scope,
                allowed_graphs=graph_scope,
                max_limit=cap,
            )
            rows = self.repository.sparql_select(query)
            if len(rows) >= cap:
                complete = False
                warnings.append(
                    f"The related-product {dimension} query reached the server "
                    "row cap; narrow or page a matching query before claiming completeness."
                )
            for row in rows:
                related_iri = str(row.get("relatedProduct") or "")
                related_id = unquote(
                    related_iri.split("product-model:", 1)[-1]
                )
                if not related_id or related_id == model_id:
                    continue
                item = related.setdefault(
                    related_id,
                    {
                        "model_id": related_id,
                        "shared_dimensions": [],
                        "evidence": [],
                    },
                )
                if dimension not in item["shared_dimensions"]:
                    item["shared_dimensions"].append(dimension)
                evidence = {
                    "dimension": dimension,
                    "shared_value": row.get("sharedValue"),
                    "match_basis": RELATED_MATCHES[dimension][1],
                }
                if evidence not in item["evidence"]:
                    item["evidence"].append(evidence)
        for item in related.values():
            item["shared_dimensions"].sort()
            item["score"] = len(item["shared_dimensions"])
        return {
            "model_id": model_id,
            "dimensions": selected_dimensions,
            "view": "current",
            "total_models": total_models,
            "coverage": coverage,
            "complete": complete,
            "warnings": warnings,
            "related": sorted(
                related.values(),
                key=lambda item: (-item["score"], item["model_id"]),
            ),
        }
