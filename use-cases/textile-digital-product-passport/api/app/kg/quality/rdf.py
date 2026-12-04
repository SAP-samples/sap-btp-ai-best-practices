"""RDF builder and ontology for quality-report knowledge-graph attachment.

This module is the quality-side counterpart of :mod:`app.kg.rdf`. It maps a
normalized quality payload (produced by :mod:`app.kg.quality.projection`) into an
RDFLib graph of lean-plus quality nodes, and declares the quality ontology.

Design (locked with the product owner):

* **Every result cell is a node.** Chemical, colour-fastness, physical, and
  fibre-composition results each become one ``dpp:QualityObservation`` with typed
  predicates, so the graph is queryable per substance / grade / method rather
  than storing a test table as an opaque blob.
* **Methods are pulled out** as joinable/deduplicated
  ``dpp:MethodOrStandard`` nodes.
* **Linkage to the DPP graph is by shared IRI.** ``dpp:Sample dpp:represents`` the
  exact ``resource_iri("product-model"/"product-variant", material_id)`` the DPP
  import graph mints, so a single SPARQL query spanning the quality and DPP data
  graphs traverses straight from a lab result into the product's DPP facts.

Quality node IRIs are minted by :func:`quality_resource_iri` (kinds in
``QUALITY_RESOURCE_KINDS``). The DPP ``resource_iri`` is reused only for the
product-link target and the source-snapshot provenance node, whose kinds already
exist in the DPP collection registry.

``TestExecution`` and ``ExtractionProvenance`` are intentionally deferred: the
current extraction produces no data for them. ``QualityObservation`` already
carries its method as a separate linked node, so a future
``dpp:producedBy -> dpp:TestExecution`` edge can be added without reshaping it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from app.kg.quality.terms import (
    QUALITY_ONTOLOGY_TERMS,
    QUALITY_RESOURCE_KINDS,
)
from app.kg.rdf import (
    BASE_IRI,
    DPP,
    _add_literal,
    _add_timestamp,
    _declare_property,
    resource_iri,
)

# Collection name -> (OWL class IRI, IRI kind root). Drives node typing.
# ``organizations_lab`` reuses the existing ``dpp:Organization`` class but a
# distinct ``organization-lab`` IRI kind so a laboratory never collides with a
# DPP supplier organization digest.
_QUALITY_COLLECTION_SPECS: dict[str, tuple[URIRef, str]] = {
    "quality_reports": (DPP.QualityReport, "quality-report"),
    "organizations_lab": (DPP.Organization, "organization-lab"),
    "samples": (DPP.Sample, "sample"),
    "sample_components": (DPP.SampleComponent, "sample-component"),
    "quality_observations": (DPP.QualityObservation, "quality-observation"),
    "methods_or_standards": (DPP.MethodOrStandard, "method-or-standard"),
}


def quality_resource_iri(kind: str, identifier: str) -> URIRef:
    """Return a stable quality-node IRI under the application namespace.

    Args:
        kind: One of :data:`QUALITY_RESOURCE_KINDS`, e.g. ``quality-observation``.
        identifier: Source identifier encoded as the final URN component.

    Returns:
        URIRef: ``urn:dpp:kg:{kind}:{percent-encoded-id}``.

    Raises:
        ValueError: If the kind is unsupported or the identifier is empty.
    """

    if kind not in QUALITY_RESOURCE_KINDS:
        raise ValueError(f"Unsupported quality RDF resource kind: {kind}")
    normalized = str(identifier).strip()
    if not normalized:
        raise ValueError("Quality resource identifiers must not be empty")
    return URIRef(f"{BASE_IRI}{kind}:{quote(normalized, safe='-._~')}")


def _add_quality_link(
    graph: Graph,
    subject: URIRef,
    predicate: URIRef,
    object_kind: str,
    object_id: Any,
) -> None:
    """Add one optional object-property link to a quality-node IRI.

    Args:
        graph: Target RDFLib graph.
        subject: Source resource.
        predicate: Object property.
        object_kind: A quality kind from :data:`QUALITY_RESOURCE_KINDS`.
        object_id: Target identifier; ``None`` omits the link.

    Returns:
        None: The graph is mutated in place.
    """

    if object_id is not None:
        graph.add((subject, predicate, quality_resource_iri(object_kind, str(object_id))))


def _add_dpp_link(
    graph: Graph,
    subject: URIRef,
    predicate: URIRef,
    object_kind: str,
    object_id: Any,
) -> None:
    """Add one optional link to a DPP-owned IRI (product model/variant, snapshot).

    Uses the DPP :func:`resource_iri` so the target IRI is byte-identical to the
    one the DPP import graph mints — this is what makes cross-graph joins work.

    Args:
        graph: Target RDFLib graph.
        subject: Source resource.
        predicate: Object property.
        object_kind: A DPP kind already registered in ``_COLLECTION_SPECS``
            (``product-model``, ``product-variant``, ``source-snapshot``).
        object_id: Target identifier; ``None`` omits the link.

    Returns:
        None: The graph is mutated in place.
    """

    if object_id is not None:
        graph.add((subject, predicate, resource_iri(object_kind, str(object_id))))


def _string_props(
    graph: Graph,
    subject: URIRef,
    record: Mapping[str, Any],
    mapping: Sequence[tuple[str, URIRef]],
) -> None:
    """Add each present record value as an optional ``xsd:string`` literal.

    Quality values are stored verbatim as strings (lab notations such as ``n.d.``,
    ``< 4.0``, ``4-5`` must survive uncoerced), matching the extraction schema's
    raw-string philosophy.

    Args:
        graph: Target RDFLib graph.
        subject: Resource receiving the literals.
        record: Source record.
        mapping: ``(record_key, predicate)`` pairs to project.

    Returns:
        None: The graph is mutated in place.
    """

    for key, predicate in mapping:
        _add_literal(graph, subject, predicate, record.get(key), XSD.string)


def _add_list_literals(
    graph: Graph,
    subject: URIRef,
    predicate: URIRef,
    values: Any,
) -> None:
    """Add one ``xsd:string`` triple per non-empty entry of a list value."""

    if not values:
        return
    for value in values:
        _add_literal(graph, subject, predicate, value, XSD.string)


def build_quality_instance_graph(
    payload: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Graph:
    """Map a normalized quality payload into an RDFLib data graph.

    Args:
        payload: Mapping of quality collection name to records. Supported
            collections are the keys of ``_QUALITY_COLLECTION_SPECS``. Every
            record requires a non-empty ``id``.

    Returns:
        Graph: RDF graph of typed quality nodes, literals, and links (both
        intra-quality links and shared-IRI links into the DPP namespace).

    Raises:
        ValueError: If a collection is unsupported or a record lacks an ``id``.
        TypeError: If a collection or record has the wrong shape.
    """

    graph = Graph()
    graph.bind("dpp", DPP)

    unsupported = set(payload) - set(_QUALITY_COLLECTION_SPECS)
    if unsupported:
        raise ValueError(f"Unsupported quality RDF collections: {sorted(unsupported)}")

    records_by_collection: dict[str, Sequence[Mapping[str, Any]]] = {}
    for collection, records in payload.items():
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise TypeError(f"{collection} must be a sequence of mappings")
        records_by_collection[collection] = records
        class_iri, kind = _QUALITY_COLLECTION_SPECS[collection]
        for record in records:
            if not isinstance(record, Mapping):
                raise TypeError(f"{collection} records must be mappings")
            identifier = str(record.get("id", "")).strip()
            if not identifier:
                raise ValueError(f"{collection} records require a non-empty id")
            subject = quality_resource_iri(kind, identifier)
            graph.add((subject, RDF.type, class_iri))
            _add_literal(graph, subject, DPP.identifier, identifier, XSD.string)
            _add_literal(graph, subject, RDFS.label, record.get("label"), None)

    _build_quality_reports(graph, records_by_collection.get("quality_reports", ()))
    _build_organizations_lab(
        graph, records_by_collection.get("organizations_lab", ())
    )
    _build_samples(graph, records_by_collection.get("samples", ()))
    _build_sample_components(
        graph, records_by_collection.get("sample_components", ())
    )
    _build_quality_observations(
        graph, records_by_collection.get("quality_observations", ())
    )
    _build_methods(graph, records_by_collection.get("methods_or_standards", ()))
    return graph


def _build_quality_reports(
    graph: Graph, records: Sequence[Mapping[str, Any]]
) -> None:
    """Build ``QualityReport`` nodes (QR1-13, QR90-101, QR102-106) and edges."""

    for record in records:
        subject = quality_resource_iri("quality-report", record["id"])
        _string_props(
            graph,
            subject,
            record,
            (
                ("report_number", DPP.reportNumber),
                ("report_date", DPP.reportDate),
                ("order_date", DPP.orderDate),
                ("testing_start_date", DPP.testingStartDate),
                ("testing_end_date", DPP.testingEndDate),
                ("material_receipt_date", DPP.materialReceiptDate),
                ("aim_of_test", DPP.aimOfTest),
                ("client_contact_person", DPP.clientContactPerson),
                ("lab_contact_person", DPP.labContactPerson),
                ("total_assessment", DPP.totalAssessment),
                ("physical_tests_verdict", DPP.physicalTestsVerdict),
                ("fibre_composition_verdict", DPP.fibreCompositionVerdict),
                ("chemical_tests_verdict", DPP.chemicalTestsVerdict),
                ("gots_verdict", DPP.gotsVerdict),
                ("eu_reach_pop_verdict", DPP.euReachPopVerdict),
                ("eu_svhc_verdict", DPP.euSvhcVerdict),
                ("switzerland_verdict", DPP.switzerlandVerdict),
                ("middle_east_verdict", DPP.middleEastVerdict),
                ("north_america_verdict", DPP.northAmericaVerdict),
                ("reason_for_non_performance", DPP.reasonForNonPerformance),
                ("client_quality_standard_version", DPP.clientQualityStandardVersion),
                ("client_rsl_version", DPP.clientRslVersion),
                ("gots_version", DPP.gotsVersion),
                ("reach_reference", DPP.reachReference),
                ("applicable_product_type", DPP.applicableProductType),
            ),
        )
        _add_list_literals(graph, subject, DPP.approver, record.get("approvers"))
        _add_list_literals(
            graph, subject, DPP.testNotPerformed, record.get("tests_not_performed")
        )
        _add_quality_link(
            graph, subject, DPP.performedByLab, "organization-lab",
            record.get("laboratory_id"),
        )
        _add_quality_link(
            graph, subject, DPP.hasSample, "sample", record.get("sample_id")
        )
        _add_dpp_link(
            graph, subject, DPP.reportSource, "source-snapshot",
            record.get("source_snapshot_id"),
        )


def _build_organizations_lab(
    graph: Graph, records: Sequence[Mapping[str, Any]]
) -> None:
    """Build laboratory ``Organization`` nodes (QR7 name label, QR8 location)."""

    for record in records:
        subject = quality_resource_iri("organization-lab", record["id"])
        _add_literal(graph, subject, DPP.labLocation, record.get("location"), XSD.string)


def _build_samples(graph: Graph, records: Sequence[Mapping[str, Any]]) -> None:
    """Build ``Sample`` nodes (QR14-27, QR34-38) and the DPP product link."""

    for record in records:
        subject = quality_resource_iri("sample", record["id"])
        _string_props(
            graph,
            subject,
            record,
            (
                ("material_id", DPP.materialId),
                ("purchase_order_id", DPP.purchaseOrderId),
                ("article_number", DPP.articleNumber),
                ("colour_id", DPP.colourId),
                ("brand", DPP.sampleBrand),
                ("season", DPP.season),
                ("product_group", DPP.productGroup),
                ("supplier_name", DPP.supplierName),
                ("supplier_address", DPP.supplierAddress),
                ("country_of_destination", DPP.countryOfDestination),
                ("sample_description", DPP.sampleDescription),
                ("type_of_test", DPP.typeOfTest),
                ("declared_fibre_composition", DPP.declaredFibreComposition),
                ("care_symbols", DPP.careSymbols),
                ("care_instructions", DPP.careInstructions),
                ("determined_composition", DPP.determinedComposition),
                ("fibre_test_method", DPP.fibreTestMethod),
                ("fibre_composition_verdict", DPP.fibreCompositionVerdictValue),
                ("fibre_deviation", DPP.fibreDeviation),
                ("regulatory_tolerance", DPP.regulatoryTolerance),
            ),
        )
        # Each resolved model/variant uses the byte-identical DPP product IRI.
        for link in record.get("product_links", ()):
            _add_dpp_link(
                graph,
                subject,
                DPP.represents,
                link["kind"],
                link.get("id"),
            )


def _build_sample_components(
    graph: Graph, records: Sequence[Mapping[str, Any]]
) -> None:
    """Build ``SampleComponent`` nodes (QR28-33) and the sample edge."""

    for record in records:
        subject = quality_resource_iri("sample-component", record["id"])
        _string_props(
            graph,
            subject,
            record,
            (
                ("component_code", DPP.componentCode),
                ("component_description", DPP.componentDescription),
                ("processing_area", DPP.processingArea),
                ("finishing", DPP.finishing),
                ("component_colour", DPP.componentColour),
                ("component_material_composition", DPP.componentMaterialComposition),
            ),
        )
        _add_quality_link(
            graph, subject, DPP.componentOfSample, "sample", record.get("sample_id")
        )


def _build_quality_observations(
    graph: Graph, records: Sequence[Mapping[str, Any]]
) -> None:
    """Build ``QualityObservation`` nodes (one per result row) and edges."""

    for record in records:
        subject = quality_resource_iri("quality-observation", record["id"])
        _string_props(
            graph,
            subject,
            record,
            (
                ("observation_kind", DPP.observationKind),
                ("test_family", DPP.testFamily),
                ("test_type", DPP.testType),
                ("substance", DPP.substance),
                ("adjacent_fibre", DPP.adjacentFibre),
                ("attribute", DPP.attribute),
                ("direction", DPP.direction),
                ("interval", DPP.interval),
                ("fibre_name", DPP.fibreName),
                ("raw_value", DPP.rawValue),
                ("qualifier", DPP.qualifier),
                ("reporting_limit", DPP.reportingLimit),
                ("unit", DPP.unit),
                ("verdict", DPP.verdict),
                ("component_ref", DPP.componentRef),
            ),
        )
        _add_quality_link(
            graph, subject, DPP.observationOf, "quality-report",
            record.get("quality_report_id"),
        )
        _add_quality_link(
            graph, subject, DPP.observedComponent, "sample-component",
            record.get("sample_component_id"),
        )
        _add_quality_link(
            graph, subject, DPP.usesMethod, "method-or-standard",
            record.get("method_id"),
        )


def _build_methods(graph: Graph, records: Sequence[Mapping[str, Any]]) -> None:
    """Build deduplicated ``MethodOrStandard`` nodes."""

    for record in records:
        subject = quality_resource_iri("method-or-standard", record["id"])
        _string_props(
            graph,
            subject,
            record,
            (
                ("method_text", DPP.methodText),
                ("method_standard_code", DPP.methodStandardCode),
            ),
        )


# ---------------------------------------------------------------------------
# Ontology
# ---------------------------------------------------------------------------

_QUALITY_CLASS_LABELS: dict[URIRef, str] = {
    DPP.QualityReport: "Quality report",
    DPP.Sample: "Sample",
    DPP.SampleComponent: "Sample component",
    DPP.QualityObservation: "Quality observation",
    DPP.MethodOrStandard: "Method or standard",
}

_QUALITY_OBJECT_PROPERTIES: dict[URIRef, tuple[str, URIRef, URIRef]] = {
    DPP.performedByLab: ("performed by lab", DPP.QualityReport, DPP.Organization),
    DPP.hasSample: ("has sample", DPP.QualityReport, DPP.Sample),
    DPP.reportSource: ("report source", DPP.QualityReport, DPP.SourceSnapshot),
    # ``represents`` targets a product model OR variant; left as rdfs:Resource so
    # no false class inference is implied (the guard is lexical, not a reasoner).
    DPP.represents: ("represents", DPP.Sample, RDFS.Resource),
    DPP.componentOfSample: ("component of sample", DPP.SampleComponent, DPP.Sample),
    DPP.observationOf: ("observation of", DPP.QualityObservation, DPP.QualityReport),
    DPP.observedComponent: (
        "observed component",
        DPP.QualityObservation,
        DPP.SampleComponent,
    ),
    DPP.usesMethod: ("uses method", DPP.QualityObservation, DPP.MethodOrStandard),
}

# Datatype properties grouped by owning class (domain). All ranges are string
# because quality values are stored verbatim.
_QUALITY_DATATYPE_DOMAINS: dict[URIRef, tuple[URIRef, ...]] = {
    DPP.QualityReport: (
        DPP.reportNumber, DPP.reportDate, DPP.orderDate, DPP.testingStartDate,
        DPP.testingEndDate, DPP.materialReceiptDate, DPP.aimOfTest,
        DPP.clientContactPerson, DPP.labContactPerson, DPP.approver,
        DPP.totalAssessment, DPP.physicalTestsVerdict, DPP.fibreCompositionVerdict,
        DPP.chemicalTestsVerdict, DPP.gotsVerdict, DPP.euReachPopVerdict,
        DPP.euSvhcVerdict, DPP.switzerlandVerdict, DPP.middleEastVerdict,
        DPP.northAmericaVerdict, DPP.testNotPerformed, DPP.reasonForNonPerformance,
        DPP.clientQualityStandardVersion, DPP.clientRslVersion, DPP.gotsVersion,
        DPP.reachReference, DPP.applicableProductType,
    ),
    DPP.Sample: (
        DPP.materialId, DPP.purchaseOrderId, DPP.articleNumber, DPP.colourId,
        DPP.sampleBrand, DPP.season, DPP.productGroup, DPP.supplierName,
        DPP.supplierAddress, DPP.countryOfDestination, DPP.sampleDescription,
        DPP.typeOfTest, DPP.declaredFibreComposition, DPP.careSymbols,
        DPP.careInstructions, DPP.determinedComposition, DPP.fibreTestMethod,
        DPP.fibreCompositionVerdictValue, DPP.fibreDeviation, DPP.regulatoryTolerance,
    ),
    DPP.SampleComponent: (
        DPP.componentCode, DPP.componentDescription, DPP.processingArea,
        DPP.finishing, DPP.componentColour, DPP.componentMaterialComposition,
    ),
    DPP.QualityObservation: (
        DPP.observationKind, DPP.testFamily, DPP.testType, DPP.substance,
        DPP.adjacentFibre, DPP.attribute, DPP.direction, DPP.interval,
        DPP.fibreName, DPP.rawValue, DPP.qualifier, DPP.reportingLimit,
        DPP.unit, DPP.verdict, DPP.componentRef,
    ),
    DPP.MethodOrStandard: (DPP.methodText, DPP.methodStandardCode),
    DPP.Organization: (DPP.labLocation,),
}


def build_quality_ontology_graph() -> Graph:
    """Build the quality ontology graph (classes + object/datatype properties).

    Ranges of object properties reuse DPP classes (``ProductModel``,
    ``Organization``, ``SourceSnapshot``) so the ontology explicitly expresses the
    shared-IRI bridge between quality and DPP data.

    Returns:
        Graph: RDFLib graph declaring the quality schema.
    """

    graph = Graph()
    graph.bind("dpp", DPP)
    graph.bind("owl", OWL)
    graph.bind("rdfs", RDFS)
    graph.bind("xsd", XSD)

    for class_iri, label in _QUALITY_CLASS_LABELS.items():
        graph.add((class_iri, RDF.type, OWL.Class))
        graph.add((class_iri, RDFS.label, Literal(label, lang="en")))
    graph.add(
        (
            DPP.QualityObservation,
            RDFS.comment,
            Literal(
                "One reported quality result cell (chemical substance, "
                "colour-fastness grade, physical measurement, or fibre share); "
                "dpp:observationKind selects which properties apply.",
                lang="en",
            ),
        )
    )
    graph.add(
        (
            DPP.Sample,
            RDFS.comment,
            Literal(
                "The tested sample; dpp:represents links it to the DPP "
                "ProductModel or ProductVariant by shared identifier IRI.",
                lang="en",
            ),
        )
    )

    for property_iri, (label, domain, range_) in _QUALITY_OBJECT_PROPERTIES.items():
        _declare_property(graph, property_iri, OWL.ObjectProperty, label, domain, range_)

    for domain, properties in _QUALITY_DATATYPE_DOMAINS.items():
        for property_iri in properties:
            label = _term_label(property_iri)
            _declare_property(
                graph, property_iri, OWL.DatatypeProperty, label, domain, XSD.string
            )
    return graph


def _term_label(property_iri: URIRef) -> str:
    """Return a human label for a datatype property from its local name."""

    local = str(property_iri)[len(BASE_IRI):]
    spaced = "".join(f" {ch.lower()}" if ch.isupper() else ch for ch in local)
    return spaced.strip()


def quality_ontology_hash() -> str:
    """Return a stable short hash of the quality ontology vocabulary.

    Used to name the shared quality ontology graph. Because the value is derived
    only from the fixed term set, the same ontology graph IRI is reused across
    reports and ``CREATE GRAPH`` stays idempotent.

    Returns:
        str: 24-character deterministic digest.
    """

    from app.kg.governance import digest

    return digest(sorted(QUALITY_ONTOLOGY_TERMS))[:24]


def quality_graph_iris(base_iri: str, job_id: str) -> tuple[str, str, str]:
    """Return the ontology, data, and provenance graph IRIs for one report.

    The ontology graph is shared across reports (its name depends only on the
    ontology hash); data and provenance graphs are per report/job so each report
    is an immutable, independently auditable subgraph.

    Args:
        base_iri: Application base IRI (``settings.kg_base_iri``).
        job_id: Quality-report job identifier.

    Returns:
        ``(ontology_iri, data_iri, provenance_iri)``. All are under ``base_iri/``
        so they satisfy the HANA graph-IRI namespace guard.
    """

    return (
        f"{base_iri}/quality/ontology/{quality_ontology_hash()}",
        f"{base_iri}/quality/report/{job_id}/data",
        f"{base_iri}/quality/report/{job_id}/provenance",
    )
