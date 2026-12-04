"""Leaf constants shared by the DPP RDF guard and the quality RDF builder.

This module intentionally has **no imports from the ``app`` package**. Both
``app.kg.rdf`` (the DPP RDF module and SPARQL guard) and ``app.kg.quality.rdf``
(the quality RDF builder) import from here. Keeping the shared vocabulary in a
dependency-free leaf module is what breaks the otherwise-circular import between
those two modules (``quality.rdf`` imports helpers from ``rdf``; ``rdf`` needs
the quality term/kind sets to widen its guard allowlists).

Two exported sets:

* ``QUALITY_ONTOLOGY_TERMS`` — every ``dpp:`` local name (OWL class labels and
  object/datatype property names) introduced by the quality ontology. These are
  unioned into ``app.kg.rdf._ONTOLOGY_TERMS`` so ``guard_select_query`` accepts
  guarded SPARQL that references quality classes and properties.
* ``QUALITY_RESOURCE_KINDS`` — the IRI "kind" roots minted by
  ``quality_resource_iri`` (e.g. ``quality-observation``). These are unioned into
  the resource-root allowlist inside ``_validate_ontology_terms`` so full
  ``<urn:dpp:kg:quality-observation:...>`` IRIs are not rejected by the
  guard.

The QR identifiers in the comments map to the workbook
DPP data model workbook (``20260721_Textiles_DPP_DataModel_v2_July2026_*.xlsx``), sheet
``Quality Report Data Model``.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# OWL classes introduced by the quality ontology.
#
# ``Organization`` is deliberately NOT listed here: the laboratory reuses the
# existing ``dpp:Organization`` class already declared by the DPP ontology (and
# already present in ``_ONTOLOGY_TERMS``). Only genuinely new class names appear
# below.
# ---------------------------------------------------------------------------
_QUALITY_CLASSES: frozenset[str] = frozenset(
    {
        "QualityReport",
        "Sample",
        "SampleComponent",
        "QualityObservation",
        "MethodOrStandard",
    }
)

# ---------------------------------------------------------------------------
# Object properties (edges) introduced by the quality ontology.
# ---------------------------------------------------------------------------
_QUALITY_OBJECT_PROPERTIES: frozenset[str] = frozenset(
    {
        "performedByLab",       # QualityReport -> Organization (laboratory)
        "hasSample",            # QualityReport -> Sample
        "reportSource",         # QualityReport -> SourceSnapshot (the PDF)
        "represents",           # Sample -> ProductModel / ProductVariant
        "componentOfSample",    # SampleComponent -> Sample
        "observationOf",        # QualityObservation -> QualityReport
        "observedComponent",    # QualityObservation -> SampleComponent
        "usesMethod",           # QualityObservation -> MethodOrStandard
    }
)

# ---------------------------------------------------------------------------
# Datatype properties (literals) introduced by the quality ontology.
# Grouped by owning class for readability; the guard only needs the flat union.
# ---------------------------------------------------------------------------
_QUALITY_DATATYPE_PROPERTIES: frozenset[str] = frozenset(
    {
        # QualityReport metadata (QR1-QR13).
        "reportNumber",
        "reportDate",
        "orderDate",
        "testingStartDate",
        "testingEndDate",
        "materialReceiptDate",
        "aimOfTest",
        "clientContactPerson",
        "labContactPerson",
        "approver",
        # QualityReport overall assessment (QR90-QR101).
        "totalAssessment",
        "physicalTestsVerdict",
        "fibreCompositionVerdict",
        "chemicalTestsVerdict",
        "gotsVerdict",
        "euReachPopVerdict",
        "euSvhcVerdict",
        "switzerlandVerdict",
        "middleEastVerdict",
        "northAmericaVerdict",
        "testNotPerformed",
        "reasonForNonPerformance",
        # QualityReport limit-value catalogues (QR102-QR106).
        "clientQualityStandardVersion",
        "clientRslVersion",
        "gotsVersion",
        "reachReference",
        "applicableProductType",
        # Sample product identification (QR14-QR22).
        "materialId",
        "purchaseOrderId",
        "articleNumber",
        "colourId",
        "sampleBrand",
        "season",
        "productGroup",
        "supplierName",
        "supplierAddress",
        "countryOfDestination",
        # Sample description (QR23-QR27).
        "sampleDescription",
        "typeOfTest",
        "declaredFibreComposition",
        "careSymbols",
        "careInstructions",
        # Sample fibre composition results (QR34-QR38).
        "determinedComposition",
        "fibreTestMethod",
        "fibreCompositionVerdictValue",
        "fibreDeviation",
        "regulatoryTolerance",
        # SampleComponent (QR28-QR33).
        "componentCode",
        "componentDescription",
        "processingArea",
        "finishing",
        "componentColour",
        "componentMaterialComposition",
        # QualityObservation (QR39-QR89 result rows).
        "observationKind",
        "testFamily",
        "testType",
        "substance",
        "adjacentFibre",
        "attribute",
        "direction",
        "interval",
        "fibreName",
        "rawValue",
        "qualifier",
        "reportingLimit",
        "unit",
        "verdict",
        "componentRef",
        # MethodOrStandard.
        "methodText",
        "methodStandardCode",
        # Organization (laboratory) supplemental literal (class itself reused).
        "labLocation",
    }
)

# Flat union consumed by the SPARQL guard's ``_ONTOLOGY_TERMS`` widening.
QUALITY_ONTOLOGY_TERMS: frozenset[str] = (
    _QUALITY_CLASSES | _QUALITY_OBJECT_PROPERTIES | _QUALITY_DATATYPE_PROPERTIES
)

# IRI kind roots minted by ``quality_resource_iri``. Registered with the guard's
# resource-root allowlist so quality node IRIs are not rejected. Note this does
# NOT include ``product-model``/``product-variant`` (the Sample ``represents``
# targets) or ``source-snapshot`` (the PDF provenance node): those are DPP kinds
# already present in ``_COLLECTION_SPECS`` and minted with the DPP ``resource_iri``.
QUALITY_RESOURCE_KINDS: frozenset[str] = frozenset(
    {
        "quality-report",
        "sample",
        "sample-component",
        "quality-observation",
        "method-or-standard",
        "organization-lab",
    }
)
