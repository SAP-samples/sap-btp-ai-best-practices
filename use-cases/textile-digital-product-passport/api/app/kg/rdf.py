"""RDF mapping and read-only SPARQL safety helpers for the DPP POC.

The module deliberately contains no persistence, API, HANA, or LLM behavior.
It defines stable RDF identifiers, maps normalized DPP records into RDFLib
graphs, builds the small supporting ontology, serializes N-Triples in bounded
chunks, and prepares constrained SELECT queries for an external executor.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any
from urllib.parse import quote

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD
from rdflib.plugins.sparql.parser import parseQuery

from app.kg.domain import FieldContract
from app.kg.quality.terms import QUALITY_ONTOLOGY_TERMS, QUALITY_RESOURCE_KINDS

BASE_IRI = "urn:dpp:kg:"
DPP = Namespace(BASE_IRI)

_COLLECTION_SPECS = {
    "product_models": (DPP.ProductModel, "product-model"),
    "product_variants": (DPP.ProductVariant, "product-variant"),
    "purchase_orders": (DPP.PurchaseOrder, "purchase-order"),
    "purchase_order_items": (DPP.PurchaseOrderItem, "purchase-order-item"),
    "component_parts": (DPP.ComponentPart, "component-part"),
    "fibre_constituents": (DPP.FibreConstituent, "fibre-constituent"),
    "recycled_content_observations": (
        DPP.RecycledContentObservation,
        "recycled-content-observation",
    ),
    "organizations": (DPP.Organization, "organization"),
    "facilities": (DPP.Facility, "facility"),
    "certifications": (DPP.Certification, "certification"),
    "field_assertions": (DPP.FieldAssertion, "field-assertion"),
    "field_revisions": (DPP.FieldRevision, "field-revision"),
    "field_definitions": (DPP.FieldDefinition, "field-definition"),
    "source_snapshots": (DPP.SourceSnapshot, "source-snapshot"),
}

_SUBJECT_TYPE_TO_KIND = {
    "ProductModel": "product-model",
    "product_model": "product-model",
    "ProductVariant": "product-variant",
    "product_variant": "product-variant",
    "PurchaseOrder": "purchase-order",
    "purchase_order": "purchase-order",
    "PurchaseOrderItem": "purchase-order-item",
    "purchase_order_item": "purchase-order-item",
    "ComponentPart": "component-part",
    "component_part": "component-part",
    "FibreConstituent": "fibre-constituent",
    "fibre_constituent": "fibre-constituent",
    "Organization": "organization",
    "organization": "organization",
    "Facility": "facility",
    "facility": "facility",
    "Certification": "certification",
    "certification": "certification",
    "RecycledContentObservation": "recycled-content-observation",
    "recycled_content_observation": "recycled-content-observation",
}

_UPDATE_KEYWORDS = {
    "ADD",
    "CLEAR",
    "COPY",
    "CREATE",
    "DELETE",
    "DROP",
    "INSERT",
    "LOAD",
    "MOVE",
    "USING",
    "WITH",
}

_ONTOLOGY_TERMS = {
    "ProductModel",
    "ProductVariant",
    "PurchaseOrder",
    "PurchaseOrderItem",
    "ComponentPart",
    "FibreConstituent",
    "Organization",
    "Facility",
    "Certification",
    "RecycledContentObservation",
    "FieldAssertion",
    "FieldRevision",
    "FieldDefinition",
    "SourceSnapshot",
    "hasVariant",
    "variantOf",
    "appearsOn",
    "identifiesVariant",
    "belongsToOrder",
    "co2Source",
    "componentSource",
    "hasRecycledContentObservation",
    "recycledObservationSource",
    "hasComponent",
    "hasFibre",
    "suppliedBy",
    "manufacturedAt",
    "operatedBy",
    "hasCertification",
    "assertionSubject",
    "definesField",
    "derivedFrom",
    "hasRevision",
    "revises",
    "revisionSource",
    "identifier",
    "brand",
    "category",
    "materialGroup",
    "expectedBusinessPartCount",
    "billOfMaterial",
    "bomSelectionDate",
    "countryOfOrigin",
    "size",
    "createdAt",
    "itemNumber",
    "stockSegment",
    "co2TotalTonnes",
    "co2MaterialTonnes",
    "co2ProductTonnes",
    "co2TransportUpstreamTonnes",
    "co2TransportDownstreamTonnes",
    "kgCO2ePerGarment",
    "transportMode",
    "pcfMethodology",
    "pcfReferenceYear",
    "orderQuantity",
    "orderUnit",
    "co2GovernanceStatus",
    "partCode",
    "componentItemNumber",
    "componentMaterial",
    "componentQuantity",
    "componentUnit",
    "textileDeclarationFlag",
    "componentSourceSystem",
    "componentDescription",
    "componentMaterialGroup",
    "componentIncludedInRecyclability",
    "fibreType",
    "percentage",
    "country",
    "certificationType",
    "certificateName",
    "certificateText",
    "certificateSequence",
    "validFrom",
    "validUntil",
    "observationBasis",
    "observationSourceSystem",
    "componentPosition",
    "headerNetWeight",
    "recycledWeight",
    "weightUnit",
    "plant",
    "multipart",
    "sourceSystem",
    "sourceUri",
    "contentHash",
    "capturedAt",
    "fieldId",
    "fieldName",
    "definition",
    "fieldType",
    "cardinality",
    "granularity",
    "unit",
    "obligation",
    "pocDisposition",
    "accessRights",
    "sourceField",
    "contractSourceSystem",
    "calculation",
    "contractHash",
    "assertionValue",
    "evidenceView",
    "governanceStatus",
    "selected",
    "observedAt",
    "recordedAt",
    "assertedAt",
    "effectiveAt",
    "revisionValue",
    "revisedAt",
}
# Quality-report ontology terms (classes + properties introduced by
# app.kg.quality.rdf) are unioned in so guard_select_query accepts guarded
# SPARQL that traverses quality nodes. Kept in the leaf app.kg.quality.terms
# module to avoid an import cycle with the quality RDF builder.
_ONTOLOGY_TERMS |= QUALITY_ONTOLOGY_TERMS


def resource_iri(kind: str, identifier: str) -> URIRef:
    """Return a stable POC resource IRI.

    Args:
        kind: One of the entity-kind values declared by this module, such as
            ``product-model`` or ``source-snapshot``.
        identifier: Source identifier to encode as the final URN component.

    Returns:
        URIRef: An IRI under ``urn:dpp:kg:`` whose identifier component is
        percent-encoded deterministically.

    Raises:
        ValueError: If the kind is unsupported or the identifier is empty.
    """
    allowed_kinds = {spec[1] for spec in _COLLECTION_SPECS.values()}
    if kind not in allowed_kinds:
        raise ValueError(f"Unsupported RDF resource kind: {kind}")
    normalized = str(identifier).strip()
    if not normalized:
        raise ValueError("RDF resource identifiers must not be empty")
    return URIRef(f"{BASE_IRI}{kind}:{quote(normalized, safe='-._~')}")


def build_instance_graph(payload: Mapping[str, Sequence[Mapping[str, Any]]]) -> Graph:
    """Map normalized DPP entities and provenance records to an RDFLib graph.

    Args:
        payload: Mapping whose supported collection names are
            ``product_models``, ``product_variants``, ``purchase_orders``,
            ``purchase_order_items``, ``component_parts``,
            ``fibre_constituents``, ``organizations``, ``facilities``,
            ``certifications``, ``field_assertions``, ``field_revisions``, and
            ``field_definitions``, and ``source_snapshots``. Every record
            requires an ``id``.

    Returns:
        Graph: RDF graph containing typed resources, links, values, timestamps,
        and source provenance. Missing optional properties are omitted.

    Raises:
        ValueError: If a collection is unsupported, a record lacks an ID, or a
            field assertion names an unsupported subject type.
        TypeError: If a collection or record has the wrong shape.
    """
    graph = Graph()
    graph.bind("dpp", DPP)

    unsupported = set(payload) - set(_COLLECTION_SPECS)
    if unsupported:
        raise ValueError(f"Unsupported RDF collections: {sorted(unsupported)}")

    records_by_collection: dict[str, Sequence[Mapping[str, Any]]] = {}
    for collection, records in payload.items():
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise TypeError(f"{collection} must be a sequence of mappings")
        records_by_collection[collection] = records
        class_iri, kind = _COLLECTION_SPECS[collection]
        for record in records:
            if not isinstance(record, Mapping):
                raise TypeError(f"{collection} records must be mappings")
            subject = resource_iri(kind, _required_id(record, collection))
            graph.add((subject, RDF.type, class_iri))
            _add_literal(graph, subject, DPP.identifier, record["id"], XSD.string)
            _add_literal(graph, subject, RDFS.label, record.get("label"), None)

    for record in records_by_collection.get("product_models", ()):
        subject = resource_iri("product-model", record["id"])
        _add_literal(graph, subject, DPP.brand, record.get("brand"), XSD.string)
        _add_literal(graph, subject, DPP.category, record.get("category"), XSD.string)
        _add_literal(
            graph, subject, DPP.materialGroup, record.get("material_group"), XSD.string
        )
        _add_literal(
            graph,
            subject,
            DPP.expectedBusinessPartCount,
            record.get("expected_business_part_count"),
            XSD.integer,
        )
        _add_literal(
            graph,
            subject,
            DPP.billOfMaterial,
            record.get("bill_of_material"),
            XSD.string,
        )
        _add_literal(
            graph,
            subject,
            DPP.bomSelectionDate,
            record.get("bom_selection_date"),
            XSD.date,
        )
        _add_literal(
            graph,
            subject,
            DPP.countryOfOrigin,
            record.get("country_of_origin"),
            XSD.string,
        )
        _add_link(graph, subject, DPP.suppliedBy, "organization", record.get("supplier_id"))
        _add_link(
            graph,
            subject,
            DPP.manufacturedAt,
            "facility",
            record.get("facility_id"),
        )
        for certification_id in record.get("certification_ids", ()):
            _add_link(
                graph,
                subject,
                DPP.hasCertification,
                "certification",
                certification_id,
            )

    for record in records_by_collection.get("product_variants", ()):
        variant = resource_iri("product-variant", record["id"])
        model_id = record.get("product_model_id")
        if model_id is not None:
            model = resource_iri("product-model", model_id)
            graph.add((model, DPP.hasVariant, variant))
            graph.add((variant, DPP.variantOf, model))
        _add_literal(graph, variant, DPP.size, record.get("size"), XSD.string)

    for record in records_by_collection.get("purchase_orders", ()):
        order = resource_iri("purchase-order", record["id"])
        _add_timestamp(graph, order, DPP.createdAt, record.get("created_at"))

    for record in records_by_collection.get("purchase_order_items", ()):
        item = resource_iri("purchase-order-item", record["id"])
        _add_link(
            graph,
            item,
            DPP.belongsToOrder,
            "purchase-order",
            record.get("purchase_order_id"),
        )
        variant_id = record.get("product_variant_id")
        if variant_id is not None:
            variant = resource_iri("product-variant", variant_id)
            graph.add((variant, DPP.appearsOn, item))
            graph.add((item, DPP.identifiesVariant, variant))
        _add_literal(graph, item, DPP.itemNumber, record.get("item_number"), XSD.string)
        _add_literal(
            graph, item, DPP.stockSegment, record.get("stock_segment"), XSD.string
        )
        for key, predicate in (
            ("co2_material_tonnes", DPP.co2MaterialTonnes),
            ("co2_product_tonnes", DPP.co2ProductTonnes),
            ("co2_transport_upstream_tonnes", DPP.co2TransportUpstreamTonnes),
            ("co2_transport_downstream_tonnes", DPP.co2TransportDownstreamTonnes),
            ("co2_total_tonnes", DPP.co2TotalTonnes),
            ("kg_co2e_per_garment", DPP.kgCO2ePerGarment),
            ("order_quantity", DPP.orderQuantity),
        ):
            value = record.get(key)
            if value is not None:
                _add_literal(graph, item, predicate, Decimal(str(value)), XSD.decimal)
        _add_literal(graph, item, DPP.orderUnit, record.get("order_unit"), XSD.string)
        _add_literal(
            graph, item, DPP.transportMode, record.get("transport_mode"), XSD.string
        )
        _add_literal(
            graph, item, DPP.pcfMethodology, record.get("pcf_methodology"), XSD.string
        )
        _add_literal(
            graph,
            item,
            DPP.pcfReferenceYear,
            record.get("pcf_reference_year"),
            XSD.gYear,
        )
        _add_literal(
            graph,
            item,
            DPP.co2GovernanceStatus,
            record.get("co2_governance_status"),
            XSD.string,
        )
        _add_link(
            graph,
            item,
            DPP.co2Source,
            "source-snapshot",
            record.get("co2_source_snapshot_id"),
        )

    for record in records_by_collection.get("component_parts", ()):
        component = resource_iri("component-part", record["id"])
        model_id = record.get("product_model_id")
        if model_id is not None:
            _add_link(
                graph,
                resource_iri("product-model", model_id),
                DPP.hasComponent,
                "component-part",
                record["id"],
            )
        _add_literal(graph, component, DPP.partCode, record.get("part_code"), XSD.string)
        _add_literal(
            graph,
            component,
            DPP.componentItemNumber,
            record.get("item_number"),
            XSD.string,
        )
        _add_literal(
            graph,
            component,
            DPP.componentMaterial,
            record.get("material"),
            XSD.string,
        )
        quantity = record.get("quantity")
        if quantity is not None:
            _add_literal(
                graph,
                component,
                DPP.componentQuantity,
                Decimal(str(quantity)),
                XSD.decimal,
            )
        _add_literal(
            graph, component, DPP.componentUnit, record.get("unit"), XSD.string
        )
        _add_literal(
            graph,
            component,
            DPP.textileDeclarationFlag,
            record.get("textile_declaration_flag"),
            XSD.string,
        )
        _add_literal(
            graph,
            component,
            DPP.componentSourceSystem,
            record.get("source"),
            XSD.string,
        )
        _add_literal(
            graph,
            component,
            DPP.componentDescription,
            record.get("component_description"),
            XSD.string,
        )
        _add_literal(
            graph,
            component,
            DPP.componentMaterialGroup,
            record.get("component_material_group"),
            XSD.string,
        )
        _add_literal(
            graph,
            component,
            DPP.componentIncludedInRecyclability,
            record.get("component_included_in_recyclability"),
            XSD.boolean,
        )
        _add_link(
            graph,
            component,
            DPP.componentSource,
            "source-snapshot",
            record.get("source_snapshot_id"),
        )

    for record in records_by_collection.get("fibre_constituents", ()):
        fibre = resource_iri("fibre-constituent", record["id"])
        component_id = record.get("component_part_id")
        if component_id is not None:
            graph.add(
                (
                    resource_iri("component-part", component_id),
                    DPP.hasFibre,
                    fibre,
                )
            )
        _add_literal(graph, fibre, DPP.fibreType, record.get("fibre_type"), XSD.string)
        percentage = record.get("percentage")
        if percentage is not None:
            _add_literal(graph, fibre, DPP.percentage, Decimal(str(percentage)), XSD.decimal)

    for record in records_by_collection.get("facilities", ()):
        _add_link(
            graph,
            resource_iri("facility", record["id"]),
            DPP.operatedBy,
            "organization",
            record.get("organization_id"),
        )
        _add_literal(
            graph,
            resource_iri("facility", record["id"]),
            DPP.country,
            record.get("country"),
            XSD.string,
        )

    for record in records_by_collection.get("certifications", ()):
        certification = resource_iri("certification", record["id"])
        _add_literal(
            graph,
            certification,
            DPP.certificationType,
            record.get("certification_type"),
            XSD.string,
        )
        _add_literal(
            graph,
            certification,
            DPP.certificateName,
            record.get("certificate_name"),
            XSD.string,
        )
        _add_literal(
            graph,
            certification,
            DPP.certificateText,
            record.get("certificate_text"),
            XSD.string,
        )
        _add_literal(
            graph,
            certification,
            DPP.certificateSequence,
            record.get("certificate_sequence"),
            XSD.integer,
        )
        _add_literal(
            graph,
            certification,
            DPP.validFrom,
            record.get("valid_from"),
            XSD.date,
        )
        _add_literal(
            graph,
            certification,
            DPP.validUntil,
            record.get("valid_until"),
            XSD.date,
        )

    for record in records_by_collection.get("recycled_content_observations", ()):
        observation = resource_iri("recycled-content-observation", record["id"])
        model_id = record.get("product_model_id")
        if model_id is not None:
            _add_link(
                graph,
                resource_iri("product-model", model_id),
                DPP.hasRecycledContentObservation,
                "recycled-content-observation",
                record["id"],
            )
        for key, predicate, datatype in (
            ("basis", DPP.observationBasis, XSD.string),
            ("percentage", DPP.percentage, XSD.decimal),
            ("component_position", DPP.componentPosition, XSD.string),
            ("header_net_weight", DPP.headerNetWeight, XSD.decimal),
            ("recycled_weight", DPP.recycledWeight, XSD.decimal),
            ("weight_unit", DPP.weightUnit, XSD.string),
            ("plant", DPP.plant, XSD.string),
            ("multipart", DPP.multipart, XSD.string),
            ("source", DPP.observationSourceSystem, XSD.string),
        ):
            value = record.get(key)
            if value is not None:
                if datatype == XSD.decimal:
                    value = Decimal(str(value))
                _add_literal(graph, observation, predicate, value, datatype)
        _add_link(
            graph,
            observation,
            DPP.recycledObservationSource,
            "source-snapshot",
            record.get("source_snapshot_id"),
        )

    for record in records_by_collection.get("source_snapshots", ()):
        snapshot = resource_iri("source-snapshot", record["id"])
        _add_literal(
            graph,
            snapshot,
            DPP.sourceSystem,
            record.get("source_system"),
            XSD.string,
        )
        _add_literal(
            graph,
            snapshot,
            DPP.sourceUri,
            record.get("source_uri"),
            XSD.anyURI,
        )
        _add_literal(graph, snapshot, DPP.contentHash, record.get("content_hash"), XSD.string)
        _add_timestamp(graph, snapshot, DPP.capturedAt, record.get("captured_at"))

    for record in records_by_collection.get("field_assertions", ()):
        assertion = resource_iri("field-assertion", record["id"])
        subject_type = record.get("subject_type")
        if subject_type not in _SUBJECT_TYPE_TO_KIND:
            raise ValueError(f"Unsupported field assertion subject type: {subject_type}")
        graph.add(
            (
                assertion,
                DPP.assertionSubject,
                resource_iri(_SUBJECT_TYPE_TO_KIND[subject_type], record["subject_id"]),
            )
        )
        _add_literal(graph, assertion, DPP.fieldId, record.get("field_id"), XSD.string)
        _add_link(
            graph,
            assertion,
            DPP.definesField,
            "field-definition",
            record.get("field_id"),
        )
        _add_literal(graph, assertion, DPP.assertionValue, record.get("value"), None)
        _add_literal(
            graph,
            assertion,
            DPP.evidenceView,
            record.get("view"),
            XSD.string,
        )
        _add_literal(
            graph,
            assertion,
            DPP.governanceStatus,
            record.get("governance_status"),
            XSD.string,
        )
        _add_literal(
            graph,
            assertion,
            DPP.selected,
            record.get("selected"),
            XSD.boolean,
        )
        _add_link(
            graph,
            assertion,
            DPP.derivedFrom,
            "source-snapshot",
            record.get("source_snapshot_id"),
        )
        _add_timestamp(graph, assertion, DPP.observedAt, record.get("observed_at"))
        _add_timestamp(graph, assertion, DPP.recordedAt, record.get("recorded_at"))
        _add_timestamp(graph, assertion, DPP.assertedAt, record.get("asserted_at"))
        _add_timestamp(graph, assertion, DPP.effectiveAt, record.get("effective_at"))

    for record in records_by_collection.get("field_revisions", ()):
        revision = resource_iri("field-revision", record["id"])
        assertion_id = record.get("assertion_id")
        if assertion_id is not None:
            assertion = resource_iri("field-assertion", assertion_id)
            graph.add((assertion, DPP.hasRevision, revision))
            graph.add((revision, DPP.revises, assertion))
        _add_literal(graph, revision, DPP.revisionValue, record.get("value"), None)
        _add_link(
            graph,
            revision,
            DPP.revisionSource,
            "source-snapshot",
            record.get("source_snapshot_id"),
        )
        _add_timestamp(graph, revision, DPP.revisedAt, record.get("revised_at"))

    return graph


def _field_contract_value(
    contract: FieldContract | Mapping[str, Any],
    *keys: str,
) -> Any:
    """Return the first available field-contract value for object or mapping."""

    for key in keys:
        value = (
            contract.get(key)
            if isinstance(contract, Mapping)
            else getattr(contract, key, None)
        )
        if value is not None:
            return value
    return None


def build_ontology_graph(
    field_contracts: Iterable[FieldContract | Mapping[str, Any]] = (),
    *,
    contract_hash: str | None = None,
) -> Graph:
    """Build the ontology and optional contract-specific field definitions.

    Args:
        field_contracts: Versioned DPP field definitions to publish in the
            contract-specific ontology graph.
        contract_hash: Contract hash used when mapping-backed definitions do
            not carry it themselves.

    Returns:
        Graph: RDFLib graph declaring the schema plus supplied field records.
    """
    graph = Graph()
    graph.bind("dpp", DPP)
    graph.bind("owl", OWL)
    graph.bind("rdfs", RDFS)
    graph.bind("xsd", XSD)

    class_labels = {
        DPP.ProductModel: "Product model",
        DPP.ProductVariant: "Product variant",
        DPP.PurchaseOrder: "Purchase order",
        DPP.PurchaseOrderItem: "Purchase order item",
        DPP.ComponentPart: "Component part",
        DPP.FibreConstituent: "Fibre constituent",
        DPP.Organization: "Organization",
        DPP.Facility: "Facility",
        DPP.Certification: "Certification",
        DPP.RecycledContentObservation: "Recycled content observation",
        DPP.FieldAssertion: "Field assertion",
        DPP.FieldRevision: "Field revision",
        DPP.FieldDefinition: "Field definition",
        DPP.SourceSnapshot: "Source snapshot",
    }
    for class_iri, label in class_labels.items():
        graph.add((class_iri, RDF.type, OWL.Class))
        graph.add((class_iri, RDFS.label, Literal(label, lang="en")))
    graph.add(
        (
            DPP.ProductModel,
            RDFS.comment,
            Literal(
                "Product-colour identifier: first 8 material characters "
                "identify the product and the next 5 identify colour.",
                lang="en",
            ),
        )
    )
    graph.add(
        (
            DPP.ProductVariant,
            RDFS.comment,
            Literal(
                "Size-specific material identifier: the 13-character "
                "product-colour identifier followed by a 3-character size code.",
                lang="en",
            ),
        )
    )
    graph.add(
        (
            DPP.FibreConstituent,
            RDFS.comment,
            Literal(
                "A fibre within one component; dpp:fibreType stores the source "
                "code and rdfs:label stores its English name.",
                lang="en",
            ),
        )
    )

    object_properties = {
        DPP.hasVariant: ("has variant", DPP.ProductModel, DPP.ProductVariant),
        DPP.variantOf: ("variant of", DPP.ProductVariant, DPP.ProductModel),
        DPP.appearsOn: ("appears on", DPP.ProductVariant, DPP.PurchaseOrderItem),
        DPP.identifiesVariant: (
            "identifies variant",
            DPP.PurchaseOrderItem,
            DPP.ProductVariant,
        ),
        DPP.belongsToOrder: (
            "belongs to order",
            DPP.PurchaseOrderItem,
            DPP.PurchaseOrder,
        ),
        DPP.co2Source: (
            "CO2 source",
            DPP.PurchaseOrderItem,
            DPP.SourceSnapshot,
        ),
        DPP.componentSource: (
            "component source",
            DPP.ComponentPart,
            DPP.SourceSnapshot,
        ),
        DPP.hasRecycledContentObservation: (
            "has recycled content observation",
            DPP.ProductModel,
            DPP.RecycledContentObservation,
        ),
        DPP.recycledObservationSource: (
            "recycled observation source",
            DPP.RecycledContentObservation,
            DPP.SourceSnapshot,
        ),
        DPP.hasComponent: ("has component", DPP.ProductModel, DPP.ComponentPart),
        DPP.hasFibre: ("has fibre", DPP.ComponentPart, DPP.FibreConstituent),
        DPP.suppliedBy: ("supplied by", DPP.ProductModel, DPP.Organization),
        DPP.manufacturedAt: ("manufactured at", DPP.ProductModel, DPP.Facility),
        DPP.operatedBy: ("operated by", DPP.Facility, DPP.Organization),
        DPP.hasCertification: (
            "has certification",
            DPP.ProductModel,
            DPP.Certification,
        ),
        DPP.assertionSubject: (
            "assertion subject",
            DPP.FieldAssertion,
            RDFS.Resource,
        ),
        DPP.definesField: (
            "defines field",
            DPP.FieldAssertion,
            DPP.FieldDefinition,
        ),
        DPP.derivedFrom: (
            "derived from",
            DPP.FieldAssertion,
            DPP.SourceSnapshot,
        ),
        DPP.hasRevision: (
            "has revision",
            DPP.FieldAssertion,
            DPP.FieldRevision,
        ),
        DPP.revises: ("revises", DPP.FieldRevision, DPP.FieldAssertion),
        DPP.revisionSource: (
            "revision source",
            DPP.FieldRevision,
            DPP.SourceSnapshot,
        ),
    }
    for property_iri, (label, domain, range_) in object_properties.items():
        _declare_property(graph, property_iri, OWL.ObjectProperty, label, domain, range_)

    datatype_properties = {
        DPP.identifier: ("identifier", RDFS.Resource, XSD.string),
        DPP.brand: ("brand", DPP.ProductModel, XSD.string),
        DPP.category: ("category", DPP.ProductModel, XSD.string),
        DPP.materialGroup: ("material group", DPP.ProductModel, XSD.string),
        DPP.expectedBusinessPartCount: (
            "expected business part count",
            DPP.ProductModel,
            XSD.integer,
        ),
        DPP.billOfMaterial: (
            "bill of material",
            DPP.ProductModel,
            XSD.string,
        ),
        DPP.bomSelectionDate: (
            "BOM selection date",
            DPP.ProductModel,
            XSD.date,
        ),
        DPP.countryOfOrigin: ("country of origin", DPP.ProductModel, XSD.string),
        DPP.size: ("size", DPP.ProductVariant, XSD.string),
        DPP.createdAt: ("created at", DPP.PurchaseOrder, XSD.dateTime),
        DPP.itemNumber: ("item number", DPP.PurchaseOrderItem, XSD.string),
        DPP.stockSegment: ("stock segment", DPP.PurchaseOrderItem, XSD.string),
        DPP.co2TotalTonnes: (
            "CO2 total tonnes",
            DPP.PurchaseOrderItem,
            XSD.decimal,
        ),
        DPP.co2MaterialTonnes: (
            "CO2 material tonnes",
            DPP.PurchaseOrderItem,
            XSD.decimal,
        ),
        DPP.co2ProductTonnes: (
            "CO2 product tonnes",
            DPP.PurchaseOrderItem,
            XSD.decimal,
        ),
        DPP.co2TransportUpstreamTonnes: (
            "CO2 upstream transport tonnes",
            DPP.PurchaseOrderItem,
            XSD.decimal,
        ),
        DPP.co2TransportDownstreamTonnes: (
            "CO2 downstream transport tonnes",
            DPP.PurchaseOrderItem,
            XSD.decimal,
        ),
        DPP.kgCO2ePerGarment: (
            "kilograms CO2 equivalent per garment",
            DPP.PurchaseOrderItem,
            XSD.decimal,
        ),
        DPP.orderQuantity: (
            "order quantity",
            DPP.PurchaseOrderItem,
            XSD.decimal,
        ),
        DPP.orderUnit: ("order unit", DPP.PurchaseOrderItem, XSD.string),
        DPP.transportMode: ("transport mode", DPP.PurchaseOrderItem, XSD.string),
        DPP.pcfMethodology: (
            "PCF methodology",
            DPP.PurchaseOrderItem,
            XSD.string,
        ),
        DPP.pcfReferenceYear: (
            "PCF reference year",
            DPP.PurchaseOrderItem,
            XSD.gYear,
        ),
        DPP.co2GovernanceStatus: (
            "CO2 governance status",
            DPP.PurchaseOrderItem,
            XSD.string,
        ),
        DPP.partCode: ("part code", DPP.ComponentPart, XSD.string),
        DPP.componentItemNumber: (
            "component item number",
            DPP.ComponentPart,
            XSD.string,
        ),
        DPP.componentMaterial: (
            "component material",
            DPP.ComponentPart,
            XSD.string,
        ),
        DPP.componentQuantity: (
            "component quantity",
            DPP.ComponentPart,
            XSD.decimal,
        ),
        DPP.componentUnit: ("component unit", DPP.ComponentPart, XSD.string),
        DPP.textileDeclarationFlag: (
            "textile declaration flag",
            DPP.ComponentPart,
            XSD.string,
        ),
        DPP.componentSourceSystem: (
            "component source system",
            DPP.ComponentPart,
            XSD.string,
        ),
        DPP.componentDescription: (
            "component description",
            DPP.ComponentPart,
            XSD.string,
        ),
        DPP.componentMaterialGroup: (
            "component material group",
            DPP.ComponentPart,
            XSD.string,
        ),
        DPP.componentIncludedInRecyclability: (
            "component included in recyclability assessment",
            DPP.ComponentPart,
            XSD.boolean,
        ),
        DPP.fibreType: ("fibre type", DPP.FibreConstituent, XSD.string),
        DPP.percentage: ("percentage", DPP.FibreConstituent, XSD.decimal),
        DPP.country: ("country", DPP.Facility, XSD.string),
        DPP.certificationType: (
            "certification type",
            DPP.Certification,
            XSD.string,
        ),
        DPP.certificateName: (
            "certificate name",
            DPP.Certification,
            XSD.string,
        ),
        DPP.certificateText: (
            "certificate text",
            DPP.Certification,
            XSD.string,
        ),
        DPP.certificateSequence: (
            "certificate sequence",
            DPP.Certification,
            XSD.integer,
        ),
        DPP.validFrom: ("valid from", DPP.Certification, XSD.date),
        DPP.validUntil: ("valid until", DPP.Certification, XSD.date),
        DPP.observationBasis: (
            "observation basis",
            DPP.RecycledContentObservation,
            XSD.string,
        ),
        DPP.observationSourceSystem: (
            "observation source system",
            DPP.RecycledContentObservation,
            XSD.string,
        ),
        DPP.componentPosition: (
            "component position",
            DPP.RecycledContentObservation,
            XSD.string,
        ),
        DPP.headerNetWeight: (
            "header net weight",
            DPP.RecycledContentObservation,
            XSD.decimal,
        ),
        DPP.recycledWeight: (
            "recycled weight",
            DPP.RecycledContentObservation,
            XSD.decimal,
        ),
        DPP.weightUnit: (
            "weight unit",
            DPP.RecycledContentObservation,
            XSD.string,
        ),
        DPP.plant: ("plant", DPP.RecycledContentObservation, XSD.string),
        DPP.multipart: (
            "multipart",
            DPP.RecycledContentObservation,
            XSD.string,
        ),
        DPP.sourceSystem: ("source system", DPP.SourceSnapshot, XSD.string),
        DPP.sourceUri: ("source URI", DPP.SourceSnapshot, XSD.anyURI),
        DPP.contentHash: ("content hash", DPP.SourceSnapshot, XSD.string),
        DPP.capturedAt: ("captured at", DPP.SourceSnapshot, XSD.dateTime),
        DPP.fieldId: ("field ID", DPP.FieldAssertion, XSD.string),
        DPP.fieldName: ("field name", DPP.FieldDefinition, XSD.string),
        DPP.definition: ("definition", DPP.FieldDefinition, XSD.string),
        DPP.fieldType: ("field type", DPP.FieldDefinition, XSD.string),
        DPP.cardinality: ("cardinality", DPP.FieldDefinition, XSD.string),
        DPP.granularity: ("granularity", DPP.FieldDefinition, XSD.string),
        DPP.unit: ("unit", DPP.FieldDefinition, XSD.string),
        DPP.obligation: ("obligation", DPP.FieldDefinition, XSD.string),
        DPP.pocDisposition: (
            "POC disposition",
            DPP.FieldDefinition,
            XSD.string,
        ),
        DPP.accessRights: ("access rights", DPP.FieldDefinition, XSD.string),
        DPP.contractSourceSystem: (
            "contract source system",
            DPP.FieldDefinition,
            XSD.string,
        ),
        DPP.sourceField: ("source field", DPP.FieldDefinition, XSD.string),
        DPP.calculation: ("calculation", DPP.FieldDefinition, XSD.string),
        DPP.contractHash: ("contract hash", DPP.FieldDefinition, XSD.string),
        DPP.assertionValue: ("assertion value", DPP.FieldAssertion, RDFS.Literal),
        DPP.evidenceView: ("evidence view", DPP.FieldAssertion, XSD.string),
        DPP.governanceStatus: (
            "governance status",
            DPP.FieldAssertion,
            XSD.string,
        ),
        DPP.selected: ("selected", DPP.FieldAssertion, XSD.boolean),
        DPP.observedAt: ("observed at", DPP.FieldAssertion, XSD.dateTime),
        DPP.recordedAt: ("recorded at", DPP.FieldAssertion, XSD.dateTime),
        DPP.assertedAt: ("asserted at", DPP.FieldAssertion, XSD.dateTime),
        DPP.effectiveAt: ("effective at", DPP.FieldAssertion, XSD.dateTime),
        DPP.revisionValue: ("revision value", DPP.FieldRevision, RDFS.Literal),
        DPP.revisedAt: ("revised at", DPP.FieldRevision, XSD.dateTime),
    }
    for property_iri, (label, domain, range_) in datatype_properties.items():
        _declare_property(graph, property_iri, OWL.DatatypeProperty, label, domain, range_)

    for contract in field_contracts:
        field_id_value = _field_contract_value(contract, "field_id")
        if not field_id_value:
            raise ValueError("Field contract requires a field_id")
        field_id = str(field_id_value)
        definition = resource_iri("field-definition", field_id)
        graph.add((definition, RDF.type, DPP.FieldDefinition))
        _add_literal(graph, definition, DPP.identifier, field_id, XSD.string)
        _add_literal(
            graph,
            definition,
            RDFS.label,
            _field_contract_value(contract, "name", "field_name"),
            None,
        )
        for predicate, keys in (
            (DPP.fieldName, ("name", "field_name")),
            (DPP.definition, ("definition",)),
            (DPP.fieldType, ("field_type",)),
            (DPP.cardinality, ("cardinality",)),
            (DPP.granularity, ("granularity",)),
            (DPP.unit, ("unit",)),
            (DPP.obligation, ("obligation",)),
            (DPP.pocDisposition, ("poc_disposition",)),
            (DPP.accessRights, ("access_rights",)),
            (DPP.contractSourceSystem, ("source_system",)),
            (DPP.sourceField, ("source_field",)),
            (DPP.calculation, ("calculation",)),
        ):
            _add_literal(
                graph,
                definition,
                predicate,
                _field_contract_value(contract, *keys),
                XSD.string,
            )
        _add_literal(
            graph,
            definition,
            DPP.contractHash,
            _field_contract_value(contract, "contract_hash") or contract_hash,
            XSD.string,
        )

    return graph


def serialize_ntriples_chunks(graph: Graph, max_triples: int = 1_000) -> Iterator[str]:
    """Yield deterministic N-Triples text in bounded triple-count chunks.

    Args:
        graph: RDFLib graph to serialize.
        max_triples: Maximum number of N-Triples statements in each yielded
            chunk. The default is 1,000.

    Yields:
        str: A newline-terminated N-Triples chunk. Empty graphs yield nothing.

    Raises:
        ValueError: If ``max_triples`` is less than one.
    """
    if max_triples < 1:
        raise ValueError("max_triples must be at least 1")
    lines = sorted(
        f"{subject.n3()} {predicate.n3()} {object_.n3()} .\n"
        for subject, predicate, object_ in graph
    )
    for start in range(0, len(lines), max_triples):
        yield "".join(lines[start : start + max_triples])


def guard_select_query(
    query: str,
    *,
    active_graphs: Iterable[str],
    allowed_graphs: Collection[str],
    max_limit: int = 100,
) -> str:
    """Validate and constrain one read-only SPARQL SELECT query.

    The guard parses both the caller query and the rewritten query with
    RDFLib. Before rewriting, it masks comments, strings, and IRIs for lexical
    checks; requires exactly one SELECT; rejects update verbs, SERVICE, GRAPH,
    and caller-supplied dataset clauses; injects only active graph IRIs present
    in the allowlist; and adds or caps LIMIT at 100.

    Args:
        query: Caller-supplied SPARQL query.
        active_graphs: Graph IRIs that should form the query dataset.
        allowed_graphs: Complete graph-IRI allowlist for the current caller.
        max_limit: Requested result cap. Values above 100 are reduced to 100.

    Returns:
        str: Parsed SELECT query with injected FROM clauses and a bounded LIMIT.

    Raises:
        TypeError: If the query is not a string.
        ValueError: If the query is empty, malformed, unsafe, lacks an active
            graph, requests a non-allowlisted graph, or has an invalid limit.
    """
    if not isinstance(query, str):
        raise TypeError("SPARQL query must be a string")
    if not query.strip():
        raise ValueError("SPARQL query must not be empty")
    if max_limit < 1:
        raise ValueError("max_limit must be at least 1")
    cap = min(max_limit, 100)

    masked = _mask_sparql_literals_and_comments(query)
    select_matches = _keyword_matches(masked, "SELECT")
    if len(select_matches) != 1:
        raise ValueError("Exactly one SPARQL SELECT is required")

    for keyword in sorted(_UPDATE_KEYWORDS | {"SERVICE", "GRAPH", "FROM"}):
        if _keyword_matches(masked, keyword):
            raise ValueError(f"SPARQL keyword is not allowed: {keyword}")

    _parse_select(query)
    _validate_ontology_terms(query)

    allowed = {str(graph_iri) for graph_iri in allowed_graphs}
    active = sorted({str(graph_iri) for graph_iri in active_graphs})
    if not active:
        raise ValueError("At least one active graph is required")
    for graph_iri in active:
        _validate_graph_iri(graph_iri)
        if graph_iri not in allowed:
            raise ValueError(f"Active graph is not allowlisted: {graph_iri}")

    bounded_query = _bound_limit(query, cap)
    bounded_masked = _mask_sparql_literals_and_comments(bounded_query)
    select_match = _keyword_matches(bounded_masked, "SELECT")[0]
    dataset_start = re.search(
        r"\bWHERE\b|\{",
        bounded_masked[select_match.end() :],
        flags=re.IGNORECASE,
    )
    if dataset_start is None:
        raise ValueError("SELECT query must contain a graph pattern")
    insertion = select_match.end() + dataset_start.start()
    from_clauses = "\n" + "\n".join(f"FROM <{graph_iri}>" for graph_iri in active) + "\n"
    prepared = bounded_query[:insertion] + from_clauses + bounded_query[insertion:]
    _parse_select(prepared)
    return prepared


def _validate_ontology_terms(query: str) -> None:
    """Reject names absent from the DPP ontology namespace.

    Args:
        query: Parsed SPARQL query submitted by the model.

    Raises:
        ValueError: If a prefix bound to the DPP namespace uses an unknown
            class or property.
    """

    prefixes = {
        prefix: iri
        for prefix, iri in re.findall(
            r"\bPREFIX\s+([A-Za-z_][\w.-]*):\s*<([^>]+)>",
            query,
            flags=re.IGNORECASE,
        )
    }
    allowed_namespaces = {
        BASE_IRI,
        str(RDF),
        str(RDFS),
        str(XSD),
        str(OWL),
    }
    unknown_namespaces = sorted(
        {iri for iri in prefixes.values() if iri not in allowed_namespaces}
    )
    if unknown_namespaces:
        raise ValueError(
            f"Unknown SPARQL ontology namespaces: {unknown_namespaces}"
        )
    masked_query = _mask_sparql_literals_and_comments(query)
    for prefix, iri in prefixes.items():
        if iri != BASE_IRI:
            continue
        terms = re.findall(
            rf"(?<![\w.-]){re.escape(prefix)}:([A-Za-z_][\w.-]*)",
            masked_query,
        )
        unknown = sorted(set(terms) - _ONTOLOGY_TERMS)
        if unknown:
            raise ValueError(f"Unknown DPP ontology terms: {unknown}")

    resource_roots = {
        spec[1] for spec in _COLLECTION_SPECS.values()
    } | QUALITY_RESOURCE_KINDS
    unknown_iris = []
    for iri in re.findall(r"<([^>]+)>", query):
        if not iri.startswith(BASE_IRI):
            continue
        if iri == BASE_IRI:
            continue
        local_name = iri[len(BASE_IRI) :]
        if local_name in _ONTOLOGY_TERMS:
            continue
        if any(local_name.startswith(f"{root}:") for root in resource_roots):
            continue
        unknown_iris.append(local_name)
    if unknown_iris:
        raise ValueError(f"Unknown DPP ontology terms: {sorted(set(unknown_iris))}")


def build_planner_schema_query(ontology_graph_iri: str) -> str:
    """Build a selective CONSTRUCT for the LLM's compact KG contract.

    Args:
        ontology_graph_iri: Active application-owned ontology graph IRI.

    Returns:
        Read-only SPARQL retaining structural terms plus each field ID, name,
        and definition while excluding larger operational contract metadata.

    Raises:
        ValueError: If the graph IRI is not safe to interpolate.
    """

    _validate_graph_iri(ontology_graph_iri)
    return (
        f"PREFIX rdf: <{RDF}>\n"
        f"PREFIX rdfs: <{RDFS}>\n"
        f"PREFIX owl: <{OWL}>\n"
        f"PREFIX dpp: <{DPP}>\n"
        "CONSTRUCT {\n"
        "  ?term rdf:type ?type .\n"
        "  ?term rdfs:label ?label .\n"
        "  ?term rdfs:comment ?comment .\n"
        "  ?term rdfs:domain ?domain .\n"
        "  ?term rdfs:range ?range .\n"
        "  ?term rdfs:subClassOf ?parent .\n"
        "  ?field rdf:type dpp:FieldDefinition .\n"
        "  ?field dpp:identifier ?fieldId .\n"
        "  ?field rdfs:label ?fieldName .\n"
        "  ?field dpp:definition ?definition .\n"
        "}\n"
        f"FROM <{ontology_graph_iri}>\n"
        "WHERE {\n"
        "  {\n"
        "    ?term rdf:type ?type .\n"
        "    VALUES ?type { owl:Class owl:ObjectProperty owl:DatatypeProperty }\n"
        "    OPTIONAL { ?term rdfs:label ?label }\n"
        "    OPTIONAL { ?term rdfs:comment ?comment }\n"
        "    OPTIONAL { ?term rdfs:domain ?domain }\n"
        "    OPTIONAL { ?term rdfs:range ?range }\n"
        "    OPTIONAL { ?term rdfs:subClassOf ?parent }\n"
        "  }\n"
        "  UNION\n"
        "  {\n"
        "    ?field rdf:type dpp:FieldDefinition ;\n"
        "           dpp:identifier ?fieldId ;\n"
        "           rdfs:label ?fieldName .\n"
        "    OPTIONAL { ?field dpp:definition ?definition }\n"
        "  }\n"
        "}"
    )


def serialize_planner_schema(graph: Graph) -> str:
    """Serialize structural Turtle plus a compact dynamic DPP field catalog.

    Args:
        graph: Structural ontology graph returned by HANA.

    Returns:
        Valid Turtle supplied to SPARQL generation. Field-definition triples
        are represented as deterministic comment lines containing only ID,
        name, and definition to avoid repeated RDF syntax.
    """

    field_definitions = set(graph.subjects(RDF.type, DPP.FieldDefinition))
    structural = Graph()
    for prefix, namespace in (
        ("dpp", DPP),
        ("owl", OWL),
        ("rdf", RDF),
        ("rdfs", RDFS),
        ("xsd", XSD),
    ):
        structural.bind(prefix, namespace, replace=True)
    for triple in graph:
        if triple[0] not in field_definitions:
            structural.add(triple)

    serialized = structural.serialize(format="turtle").rstrip()
    if not field_definitions:
        return serialized + "\n"

    field_rows: list[tuple[str, str, str]] = []
    for field in field_definitions:
        identifier = graph.value(field, DPP.identifier)
        name = graph.value(field, RDFS.label)
        definition = graph.value(field, DPP.definition)
        if identifier is None or name is None:
            continue
        field_rows.append(
            tuple(
                " ".join(str(value or "").split()).replace("|", "/")
                for value in (identifier, name, definition)
            )
        )
    lines = [
        serialized,
        "",
        "# DPP field catalog: field ID | field name | definition",
        *(
            f"# {field_id} | {name} | {definition}"
            for field_id, name, definition in sorted(field_rows)
        ),
    ]
    return "\n".join(lines) + "\n"


def _required_id(record: Mapping[str, Any], collection: str) -> str:
    """Return and validate the required identifier of one payload record.

    Args:
        record: Entity or provenance record being mapped.
        collection: Collection name used in validation messages.

    Returns:
        str: Non-empty identifier.

    Raises:
        ValueError: If the record lacks a non-empty ``id`` value.
    """
    identifier = str(record.get("id", "")).strip()
    if not identifier:
        raise ValueError(f"{collection} records require a non-empty id")
    return identifier


def _add_literal(
    graph: Graph,
    subject: URIRef,
    predicate: URIRef,
    value: Any,
    datatype: URIRef | None,
) -> None:
    """Add one optional RDF literal without converting missing values.

    Args:
        graph: Target RDFLib graph.
        subject: Resource receiving the literal.
        predicate: Literal property.
        value: Python value; ``None`` means the triple is omitted.
        datatype: Explicit datatype or ``None`` for RDFLib inference.

    Returns:
        None: The graph is mutated in place.
    """
    if value is not None:
        graph.add((subject, predicate, Literal(value, datatype=datatype)))


def _add_timestamp(
    graph: Graph,
    subject: URIRef,
    predicate: URIRef,
    value: str | datetime | None,
) -> None:
    """Validate and add one optional ISO-8601 timestamp literal.

    Args:
        graph: Target RDFLib graph.
        subject: Resource receiving the timestamp.
        predicate: Timestamp property.
        value: ISO-8601 string, datetime, or ``None``.

    Returns:
        None: The graph is mutated in place.

    Raises:
        ValueError: If a string is not a valid ISO-8601 datetime.
        TypeError: If the value is neither a string nor datetime.
    """
    if value is None:
        return
    if isinstance(value, datetime):
        normalized = value.isoformat()
    elif isinstance(value, str):
        normalized = value.strip()
        datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    else:
        raise TypeError("Timestamp values must be ISO-8601 strings or datetime objects")
    graph.add((subject, predicate, Literal(normalized, datatype=XSD.dateTime)))


def _add_link(
    graph: Graph,
    subject: URIRef,
    predicate: URIRef,
    object_kind: str,
    object_id: Any,
) -> None:
    """Add one optional object-property link to a stable resource IRI.

    Args:
        graph: Target RDFLib graph.
        subject: Source resource.
        predicate: Object property.
        object_kind: Supported target resource kind.
        object_id: Target identifier; ``None`` omits the link.

    Returns:
        None: The graph is mutated in place.
    """
    if object_id is not None:
        graph.add((subject, predicate, resource_iri(object_kind, str(object_id))))


def _declare_property(
    graph: Graph,
    property_iri: URIRef,
    property_type: URIRef,
    label: str,
    domain: URIRef,
    range_: URIRef,
) -> None:
    """Declare one labeled ontology property with domain and range.

    Args:
        graph: Ontology graph being built.
        property_iri: Property resource.
        property_type: ``owl:ObjectProperty`` or ``owl:DatatypeProperty``.
        label: English display label.
        domain: RDFS domain resource.
        range_: RDFS range resource.

    Returns:
        None: The graph is mutated in place.
    """
    graph.add((property_iri, RDF.type, property_type))
    graph.add((property_iri, RDFS.label, Literal(label, lang="en")))
    graph.add((property_iri, RDFS.domain, domain))
    graph.add((property_iri, RDFS.range, range_))


def _mask_sparql_literals_and_comments(query: str) -> str:
    """Mask lexical regions where apparent SPARQL keywords are inert.

    Args:
        query: Raw SPARQL text.

    Returns:
        str: Same-length text with comments, quoted strings, and IRI contents
        replaced by spaces while newlines and structural characters remain.
    """
    masked = list(query)
    index = 0
    length = len(query)
    while index < length:
        char = query[index]
        if char == "#":
            end = query.find("\n", index)
            end = length if end == -1 else end
            masked[index:end] = " " * (end - index)
            index = end
            continue
        if char in {"'", '"'}:
            delimiter = char * 3 if query.startswith(char * 3, index) else char
            end = index + len(delimiter)
            while end < length:
                if query.startswith(delimiter, end) and _preceding_backslashes(query, end) % 2 == 0:
                    end += len(delimiter)
                    break
                end += 1
            for position in range(index, min(end, length)):
                if query[position] != "\n":
                    masked[position] = " "
            index = end
            continue
        if (
            char == "<"
            and index + 1 < length
            and not query[index + 1].isspace()
            and query[index + 1] != "="
        ):
            end = query.find(">", index + 1)
            if end != -1:
                end += 1
                masked[index:end] = " " * (end - index)
                index = end
                continue
        index += 1
    return "".join(masked)


def _preceding_backslashes(text: str, position: int) -> int:
    """Count consecutive backslashes immediately before a text position.

    Args:
        text: Source text.
        position: Index whose preceding escape characters should be counted.

    Returns:
        int: Number of consecutive preceding backslashes.
    """
    count = 0
    position -= 1
    while position >= 0 and text[position] == "\\":
        count += 1
        position -= 1
    return count


def _keyword_matches(masked_query: str, keyword: str) -> list[re.Match[str]]:
    """Find true keyword-shaped tokens outside variables and prefixed names.

    Args:
        masked_query: Query text returned by
            :func:`_mask_sparql_literals_and_comments`.
        keyword: Case-insensitive SPARQL keyword to locate.

    Returns:
        list[re.Match[str]]: Keyword matches suitable for counts and positions.
    """
    pattern = rf"(?<![\w?$:-]){re.escape(keyword)}(?![\w:-])"
    return list(re.finditer(pattern, masked_query, flags=re.IGNORECASE))


def _parse_select(query: str) -> None:
    """Parse a SPARQL query and require RDFLib's SELECT query production.

    Args:
        query: SPARQL text to parse.

    Returns:
        None: Successful parsing is the validation result.

    Raises:
        ValueError: If RDFLib rejects the syntax or parses a non-SELECT query.
    """
    try:
        parsed = parseQuery(query)
    except Exception as error:
        raise ValueError("Invalid SPARQL query") from error
    if len(parsed) < 2 or getattr(parsed[1], "name", None) != "SelectQuery":
        raise ValueError("Only SPARQL SELECT queries are allowed")


def _validate_graph_iri(graph_iri: str) -> None:
    """Validate a graph IRI before placing it inside a FROM clause.

    Args:
        graph_iri: Candidate absolute graph IRI.

    Returns:
        None: Successful validation is the result.

    Raises:
        ValueError: If the value is not an absolute, delimiter-safe IRI.
    """
    if ":" not in graph_iri or re.search(r'[\s<>"{}|\\^`]', graph_iri):
        raise ValueError(f"Invalid graph IRI: {graph_iri}")


def _bound_limit(query: str, cap: int) -> str:
    """Add or reduce a single numeric LIMIT clause.

    Args:
        query: Parsed caller SELECT query without dataset clauses.
        cap: Positive maximum result count, already capped at 100.

    Returns:
        str: Query containing one LIMIT no greater than ``cap``.

    Raises:
        ValueError: If more than one LIMIT keyword is present.
    """
    masked = _mask_sparql_literals_and_comments(query)
    limit_matches = _keyword_matches(masked, "LIMIT")
    if len(limit_matches) > 1:
        raise ValueError("At most one LIMIT clause is allowed")
    if limit_matches:
        match = re.match(r"\s+(\d+)", masked[limit_matches[0].end() :])
        if match is None:
            raise ValueError("LIMIT must be followed by an integer")
        value_start = limit_matches[0].end() + match.start(1)
        value_end = limit_matches[0].end() + match.end(1)
        value = min(int(match.group(1)), cap)
        return query[:value_start] + str(value) + query[value_end:]

    offset_matches = _keyword_matches(masked, "OFFSET")
    if len(offset_matches) > 1:
        raise ValueError("At most one OFFSET clause is allowed")
    if offset_matches:
        position = offset_matches[0].start()
        return query[:position] + f"LIMIT {cap}\n" + query[position:]
    return query.rstrip() + f"\nLIMIT {cap}"
