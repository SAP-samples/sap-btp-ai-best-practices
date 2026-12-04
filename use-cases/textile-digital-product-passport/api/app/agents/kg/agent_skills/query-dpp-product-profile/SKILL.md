---
name: query-dpp-product-profile
description: Query DPP identity and profile evidence for F001-F022. Use for model or variant discovery, passport metadata, identifiers, brand, product name, category, operator, or other general DPP fields.
---

# Query DPP product profile

Use this skill with `answer-kg-questions` for F001-F022 and general product
questions. F001-F022 are internal coverage identifiers: map a user's words to
`FieldDefinition` name/definition first and use an ID only in the query.

For current public brand/category, use `ProductModel/dpp:brand` and
`ProductModel/dpp:category`. These are the business matching keys. F015 assertion
values can be serialized multipart envelopes, which must not be compared as
category keys. Use scalar assertion joins only when no explicit path models
the requested fact and the stored value is a usable scalar, not serialized JSON.

## Resolve the business subject

Start from `dpp:ProductModel` or `dpp:ProductVariant` and return
`dpp:identifier`. A 13-character identifier is a product-colour model and a
16-character identifier is a size variant. Traverse `dpp:hasVariant` only when
the requested fact is variant-grain. For an eight-character prefix, discover
matching identifiers in stable order before selecting an item.

## Retrieve DPP field evidence

Use this pattern for any requested F001-F022 field whose current business path
is not explicit:

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT ?identifier ?fieldId ?fieldName ?value ?sourceSystem ?sourceUri WHERE {
  ?subject dpp:identifier ?identifier .
  ?assertion dpp:assertionSubject ?subject ;
    dpp:definesField ?field ; dpp:assertionValue ?value ;
    dpp:evidenceView "current"^^xsd:string ; dpp:selected true .
  ?field a dpp:FieldDefinition ; dpp:identifier ?fieldId ; dpp:fieldName ?fieldName .
  VALUES ?fieldId { "F013"^^xsd:string "F014"^^xsd:string "F015"^^xsd:string }
  OPTIONAL { ?assertion dpp:derivedFrom ?source .
    OPTIONAL { ?source dpp:sourceSystem ?sourceSystem }
    OPTIONAL { ?source dpp:sourceUri ?sourceUri } }
}
ORDER BY ?identifier ?fieldId
```

Replace the view and requested field IDs. For `differences`, return the value,
view, governance, and source for each assertion; do not add `dpp:selected true`
when that would discard evidence needed for the comparison.

Keep model and variant values separate. If no selected row is returned, say that
the selected view has no value for the requested field; the field remains part
of the DPP contract.

For category and multipart questions, use the current F015 structure from
`ZDPP_MATKL_MP`: material group, readable part descriptions, and expected
business-part count. Keep that expected count separate from approved F029,
which is the actual count of effective STPO items carrying a declaration flag.
The 13-character model owns composition and multipart facts; do not create a
separate category/composition result for its 16-character size variants.

## Cross-DPP scalar-field discovery

All queryable fields remain discoverable; the usual workflow ranges are routing
hints. Resolve the natural name through `FieldDefinition` metadata. Definitions
use `dpp:identifier`; assertions use `dpp:fieldId` and link through
`dpp:definesField`. Check field type, granularity, and definition before matching
values. A scalar value can be compared exactly; nested serialized JSON requires
a modeled business relationship, not substring searches. Missing values or an
unusable semantic key produce an explicit limitation.

### Resolve a natural field name

```sparql
PREFIX dpp: <urn:dpp:kg:>
SELECT DISTINCT ?fieldId ?fieldName ?definition ?fieldType ?granularity WHERE {
  ?field a dpp:FieldDefinition ; dpp:identifier ?fieldId ; dpp:fieldName ?fieldName .
  OPTIONAL { ?field dpp:definition ?definition }
  OPTIONAL { ?field dpp:fieldType ?fieldType }
  OPTIONAL { ?field dpp:granularity ?granularity }
  FILTER (CONTAINS(LCASE(STR(?fieldName)), "lei") ||
          (BOUND(?definition) && CONTAINS(LCASE(STR(?definition)), "lei")))
}
ORDER BY ?fieldId
LIMIT 20
```

### Shared scalar field

After resolving the field (example: F021, Economic Operator LEI / EORI), match
selected approved current assertions on the same field and exact nonblank scalar value. Count distinct
matching product identifiers separately from this detail page. Include view,
governance, and source when the user needs that evidence.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT DISTINCT ?identifier ?fieldId ?fieldName ?value WHERE {
  VALUES ?source { <urn:dpp:kg:product-model:3252815300420> }
  ?source a dpp:ProductModel .
  ?field a dpp:FieldDefinition ; dpp:identifier "F021"^^xsd:string ;
    dpp:identifier ?fieldId ; dpp:fieldName ?fieldName .
  ?sourceAssertion dpp:assertionSubject ?source ; dpp:definesField ?field ;
    dpp:assertionValue ?value ; dpp:evidenceView "current"^^xsd:string ;
    dpp:selected true ; dpp:governanceStatus "APPROVED"^^xsd:string .
  ?model a dpp:ProductModel ; dpp:identifier ?identifier .
  ?assertion dpp:assertionSubject ?model ; dpp:definesField ?field ;
    dpp:assertionValue ?value ; dpp:evidenceView "current"^^xsd:string ;
    dpp:selected true ; dpp:governanceStatus "APPROVED"^^xsd:string .
  FILTER (?model != ?source && isLiteral(?value) && REGEX(STR(?value), "\\S"))
}
ORDER BY ?identifier ?value
LIMIT 20
```

### Explicit printed-label scalar match

For "other products with the same printed-label value", retain printed-label
assertions for both source and candidate. Do not substitute current business
paths. For an explicit comparison, retain both views and their governance/source
without selecting a winner. Return the requested evidence families separately.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT DISTINCT ?identifier ?value ?view WHERE {
  VALUES ?source { <urn:dpp:kg:product-model:3252815300420> }
  VALUES ?view { "printed_label"^^xsd:string }
  ?source a dpp:ProductModel .
  ?field a dpp:FieldDefinition ; dpp:identifier "F021"^^xsd:string .
  ?sourceAssertion dpp:assertionSubject ?source ; dpp:definesField ?field ;
    dpp:assertionValue ?value ; dpp:evidenceView ?view ; dpp:selected true .
  ?model a dpp:ProductModel ; dpp:identifier ?identifier .
  ?assertion dpp:assertionSubject ?model ; dpp:definesField ?field ;
    dpp:assertionValue ?value ; dpp:evidenceView ?view ; dpp:selected true .
  FILTER (?model != ?source && isLiteral(?value) && REGEX(STR(?value), "\\S"))
}
ORDER BY ?identifier ?value
LIMIT 20
```

### Combined criteria on one variant

For "products having a size-M variant with an EPC UPI", use the same variant
for size and the recorded UPI. Separate variables would incorrectly accept an
M variant without that UPI plus an L variant with it. Resolve the UPI field
through metadata first; this example uses F007. Count DISTINCT model identifiers
for a product total and retrieve variant details separately if requested. The
same rule applies to criteria on one transaction.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT DISTINCT ?identifier WHERE {
  ?model a dpp:ProductModel ; dpp:identifier ?identifier ; dpp:hasVariant ?variant .
  ?variant a dpp:ProductVariant ; dpp:size "M"^^xsd:string .
  ?field a dpp:FieldDefinition ; dpp:identifier "F007"^^xsd:string .
  ?assertion dpp:assertionSubject ?variant ; dpp:definesField ?field ;
    dpp:assertionValue ?upi ; dpp:evidenceView "current"^^xsd:string ;
    dpp:selected true ; dpp:governanceStatus "APPROVED"^^xsd:string .
  FILTER (STRSTARTS(STR(?upi), "urn:epc:id:") && STR(?identifier) != "3252815300420")
}
ORDER BY ?identifier
LIMIT 20
```

### Cotton and shared category count and coverage

For "other products with cotton AND this product's category", compare the
current public category and the fibre code resolved from the qualified Cotton
label. Count keys independently from matches. `resolvedCodes = 0` means the
fibre name cannot be resolved; report unknown matching, never verified absence.
`sourceCategoryKeys = 0` means
the focus lacks a usable category; matching is unknown even if matches is zero.
`withBothKeys` counts models with both recorded keys, including nonmatches.
The population minus each coverage count identifies missing data. Keep
coverage bindings as identifier triples inside OPTIONAL for HANA compatibility.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT (COUNT(DISTINCT ?identifier) AS ?otherModels)
       (COUNT(DISTINCT ?focusCategory) AS ?sourceCategoryKeys)
       (COUNT(DISTINCT ?resolvedCode) AS ?resolvedCodes)
       (COUNT(DISTINCT ?categoryIdentifier) AS ?withCategory)
       (COUNT(DISTINCT ?fibreIdentifier) AS ?withFibre)
       (COUNT(DISTINCT ?bothIdentifier) AS ?withBothKeys)
       (COUNT(DISTINCT ?matchingIdentifier) AS ?matches) WHERE {
  BIND(<urn:dpp:kg:product-model:3252815300420> AS ?source)
  OPTIONAL {
    ?model a dpp:ProductModel ; dpp:identifier ?identifier .
    FILTER (STR(?identifier) != "3252815300420")
  }
  OPTIONAL { ?source dpp:category ?focusCategory . FILTER (REGEX(STR(?focusCategory), "\\S")) }
  OPTIONAL {
    ?resolvedFibre a dpp:FibreConstituent ; dpp:fibreType ?resolvedCode ; rdfs:label ?resolvedName .
    FILTER (LCASE(STR(?resolvedName)) = "cotton" && REGEX(STR(?resolvedCode), "\\S"))
  }
  OPTIONAL {
    ?model a dpp:ProductModel ; dpp:identifier ?categoryIdentifier ; dpp:category ?category .
    FILTER (STR(?categoryIdentifier) != "3252815300420" && REGEX(STR(?category), "\\S"))
  }
  OPTIONAL {
    ?model a dpp:ProductModel ; dpp:identifier ?fibreIdentifier ; dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?code .
    FILTER (STR(?fibreIdentifier) != "3252815300420" && REGEX(STR(?code), "\\S"))
  }
  OPTIONAL {
    ?model a dpp:ProductModel ; dpp:identifier ?bothIdentifier ; dpp:category ?anyCategory ;
      dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?anyCode .
    FILTER (STR(?bothIdentifier) != "3252815300420" && REGEX(STR(?anyCategory), "\\S") && REGEX(STR(?anyCode), "\\S"))
  }
  OPTIONAL {
    ?source dpp:category ?sharedCategory .
    ?model a dpp:ProductModel ; dpp:identifier ?matchingIdentifier ; dpp:category ?sharedCategory ;
      dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?matchingCode .
    ?namedFibre a dpp:FibreConstituent ; dpp:fibreType ?matchingCode ; rdfs:label ?name .
    FILTER (STR(?matchingIdentifier) != "3252815300420" && LCASE(STR(?name)) = "cotton" && REGEX(STR(?sharedCategory), "\\S") && REGEX(STR(?matchingCode), "\\S"))
  }
}
LIMIT 100
```

### Cotton and shared category details

Compare the count above with the distinct identifiers visible in this stable
page. A full list requires equality. Replace Cotton with the requested name.
Do not join public category to component descriptions or serialized F015 text.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?identifier ?category ?code WHERE {
  VALUES ?source { <urn:dpp:kg:product-model:3252815300420> }
  ?source a dpp:ProductModel ; dpp:category ?category .
  ?namedFibre a dpp:FibreConstituent ; rdfs:label ?name ; dpp:fibreType ?code .
  FILTER (LCASE(STR(?name)) = "cotton" && REGEX(STR(?code), "\\S"))
  ?model a dpp:ProductModel ; dpp:identifier ?identifier ; dpp:category ?category ;
    dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?code .
  FILTER (?model != ?source && REGEX(STR(?category), "\\S"))
}
ORDER BY ?identifier ?category ?code
LIMIT 20
```
