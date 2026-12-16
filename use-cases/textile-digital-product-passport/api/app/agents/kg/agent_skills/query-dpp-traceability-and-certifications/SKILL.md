---
name: query-dpp-traceability-and-certifications
description: Query DPP origin, supplier, facility, processing, certification, and sustainability-label evidence for F053-F063. Use for traceability and chain-of-custody questions.
---

# Query DPP traceability and certifications

Use this skill with `answer-kg-questions` for natural-language traceability and
certification questions. F053-F063 are internal coverage identifiers, not
required user input.

## Traceability fields

Retrieve country of origin, supplier/facility, and processing fields through
selected `FieldAssertion` evidence for the requested view. Key field IDs are
`F055` (`Tier-1 Supplier Name`), `F056` (`Tier-1 Facility Identifier (UFI)`),
and `F057` (`Tier-1 Facility Country`). Return subject
identifier, field ID/name, value, governance, and source. Do not equate product
origin with facility country or promote an ordering supplier into a factory.

Keep batch, model, and variant values at their returned grain. Use the recorded
F056 facility identifier and country with their sources when available; an
organization name or supplier-derived facility link cannot establish site identity.

## Certifications and labels

For product-specific certification evidence, traverse
`ProductModel -> hasCertification -> Certification` and return certification
type, name/text, sequence, validity, and source. Match the model, scheme, and
sequence together; a similarly named certificate on another model is not the
same identity.

Distinguish approved F061 evidence from candidate F088 labels and rejected BCI
evidence. Do not turn a certificate percentage into recycled content or infer a
supplier, origin, or chemical verdict from the certificate alone.

## Matching across products

Single-dimension shared-supplier or shared-origin discovery relative to the focus
model can use `get_related_products(model_id, dimensions=["supplier"])` (or
`["origin"]`) directly without writing SPARQL. Cross-DPP discovery defaults to
current. Use explicit `countryOfOrigin` and
`suppliedBy/rdfs:label` paths for those current recorded keys; use assertions
for scalar fields and requested alternative views. Supplier labels establish a
shared recorded name, not verified organization identity. `manufacturedAt`
may contain supplier-derived hashes: these cannot prove facility identity.
Only nonblank selected, approved current F056 values supply facility IDs.
Missing F056 is insufficient identity evidence.

Certification nodes stay product-specific. A shared `certificationType` means
a recorded scheme, not a shared certificate, current validity, or approval.
Sequence numbers are local to a product. Unless a verified certificate
identifier and issuer/identity semantics are recorded, report that certificate
identity cannot be established. Keep scheme matching separate from approved
F061 assertion evidence; never promote candidate declarations by joining them.

For all examples below, independently count distinct identifiers and missing
key coverage before claiming completeness. Use `LIMIT 20` detail pages because
model content shows at most twenty rows. Require all requested conditions.

### Shared supplier and origin

Two different organization records with the same label match by recorded name.
Both supplier name and origin must match on the same product. To add a named
fibre such as cotton, also require
`?model dpp:hasComponent/dpp:hasFibre/dpp:fibreType "CO"^^xsd:string` (declare
`xsd`), after resolving the user's material name with the materials skill.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?identifier ?supplierName ?origin WHERE {
  VALUES ?source { <urn:dpp:kg:product-model:3252815300420> }
  ?source a dpp:ProductModel ; dpp:suppliedBy/rdfs:label ?supplierName ;
    dpp:countryOfOrigin ?origin .
  ?model a dpp:ProductModel ; dpp:identifier ?identifier ;
    dpp:suppliedBy/rdfs:label ?supplierName ; dpp:countryOfOrigin ?origin .
  FILTER (?model != ?source && REGEX(STR(?supplierName), "\\S") && REGEX(STR(?origin), "\\S"))
}
ORDER BY ?identifier
LIMIT 20
```

### Recorded certification scheme

This searches for recorded `GOTS` schemes, regardless of per-product
certificate nodes or sequence. It does not answer "same certificate" or
"approved certification"; those require their own verified evidence.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT DISTINCT ?identifier ?scheme WHERE {
  ?model a dpp:ProductModel ; dpp:identifier ?identifier ; dpp:hasCertification ?certificate .
  ?certificate dpp:certificationType ?scheme .
  FILTER (?scheme = "GOTS"^^xsd:string && STR(?identifier) != "3252815300420")
}
ORDER BY ?identifier
LIMIT 20
```

### Shared facility identifiers

Use the governed F056 identifier on each product. Sharing a supplier, a
supplier-derived facility hash, or a country cannot satisfy this query.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT DISTINCT ?identifier ?facilityId WHERE {
  VALUES ?source { <urn:dpp:kg:product-model:3252815300420> }
  ?source a dpp:ProductModel .
  ?sourceAssertion dpp:assertionSubject ?source ; dpp:fieldId "F056"^^xsd:string ;
    dpp:evidenceView "current"^^xsd:string ; dpp:selected true ;
    dpp:governanceStatus "APPROVED"^^xsd:string ; dpp:assertionValue ?facilityId .
  ?model a dpp:ProductModel ; dpp:identifier ?identifier .
  ?assertion dpp:assertionSubject ?model ; dpp:fieldId "F056"^^xsd:string ;
    dpp:evidenceView "current"^^xsd:string ; dpp:selected true ;
    dpp:governanceStatus "APPROVED"^^xsd:string ; dpp:assertionValue ?facilityId .
  FILTER (?model != ?source && isLiteral(?facilityId) && REGEX(STR(?facilityId), "\\S"))
}
ORDER BY ?identifier ?facilityId
LIMIT 20
```
