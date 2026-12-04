---
name: query-dpp-materials-and-chemicals
description: Query DPP material, fibre, component, recycled-content, renewable-content, and chemical-declaration evidence for F023-F037. Use for composition and restricted-substance questions, not detailed laboratory report results.
---

# Query DPP materials and chemicals

Use this skill with `answer-kg-questions` for natural-language material and
chemical questions. F023-F037 are internal coverage identifiers, not required
user input.

## Composition

For current composition, follow the explicit path
`ProductModel -> hasComponent -> ComponentPart -> hasFibre -> FibreConstituent`.
Return model identifier, component code, `rdfs:label`, fibre code, and
`STR(?percentage)`, ordered by model, component, and fibre. Match user fibre
names case-insensitively against the qualified `rdfs:label`; do not turn
unqualified Cotton into Cotton (organic) or recycled cotton.

When `get_dpp_fields` can answer the request, retrieve `Fibre Type` and `Fibre
Percentage (by mass)` and use their aligned `details`. Treat composition as rows
keyed by component and fibre position. Never zip independent `value` or
`raw_value` arrays: their storage order is not a business join key.

Do not join component/fibre rows to purchase-order, BOM, or recycled-content
rows. Query each one-to-many path separately.

## Recycled and renewable content

Retrieve `dpp:hasRecycledContentObservation` separately. Return its declared
`observationBasis`, exact percentage, component position, weight inputs, and
source. `component_declaration` and `whole_garment_weight` are different
bases, not conflicting measurements; never average them. Certificate claim
percentages do not populate F026.

For F025 and F027-F037, use the selected `FieldAssertion -> definesField ->
FieldDefinition` pattern from `query-dpp-product-profile`. Keep the requested
view and source evidence. A missing row is a missing selected field value, not
proof that the substance, treatment, or certification is absent.

Preserve exact decimals and component grain. Do not derive fibre origin,
pre/post-consumer split, chemical compliance, or a chemical test result from a
generic material name.

When a restricted-substance question names a chemical family (APEO, azo, PFAS,
phthalates) rather than a single substance, filter on the declared family or
group field, not on free member-substance text: member names rarely contain the
family acronym, so a substance-text filter drops most of the panel. For actual
laboratory test results of such a family, route to `query-quality-reports`.

For physical BOM questions, query `componentSourceSystem "STPO"` and return
every component's English description, material group, quantity/unit,
declaration flag, and recyclability inclusion. Exclusion from recyclability is
an assessment rule, not permission to hide the component. Missing inclusion is
missing classification, not inclusion or exclusion. STPO may contain packaging
or polybag records, so do not claim packaging is absent.

## Portfolio matching examples

General similarity belongs to `get_related_products`. For a named fibre, a
percentage threshold, or combined criteria, use this skill with the base answer
skill and `query_knowledge_graph`. These examples use current business paths;
explicit printed-label/comparison requests require the corresponding assertions
and their structured evidence. Do not search composition JSON text to prove a
component join. Replace the focus and requested name/code, count before details,
and report fibre coverage separately (see the base skill's coverage example).

### Named fibre discovery

Resolve a user-entered name case-insensitively to recorded codes, then match
those codes exactly. Return distinct other product identifiers. Names such as
Cotton and Cotton (organic) resolve separately; do not silently broaden them.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?identifier ?code WHERE {
  ?namedFibre a dpp:FibreConstituent ; rdfs:label ?name ; dpp:fibreType ?code .
  FILTER (LCASE(STR(?name)) = "lyocell" && REGEX(STR(?code), "\\S"))
  ?model a dpp:ProductModel ; dpp:identifier ?identifier ;
    dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?code .
  FILTER (STR(?identifier) != "3252815300420")
}
ORDER BY ?identifier ?code
LIMIT 20
```

### Named fibre count

Run independently of the detail page; repeated components and records cannot
inflate the number of matching products. For cotton, replace only `lyocell`.
`resolvedCodes = 0` means the name cannot be resolved from recorded labels:
report an explicit limitation, never a verified absence. A positive resolution
count with `matches = 0` establishes zero recorded other-product matches.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT (COUNT(DISTINCT ?code) AS ?resolvedCodes)
       (COUNT(DISTINCT ?identifier) AS ?matches) WHERE {
  ?namedFibre a dpp:FibreConstituent ; rdfs:label ?name ; dpp:fibreType ?code .
  FILTER (LCASE(STR(?name)) = "lyocell" && REGEX(STR(?code), "\\S"))
  OPTIONAL {
    ?model a dpp:ProductModel ; dpp:identifier ?identifier ;
      dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?code .
    FILTER (STR(?identifier) != "3252815300420")
  }
}
LIMIT 100
```

### Shared fibres

Constituent IDs and percentages may differ. Join the two products at the fibre
code, and retain distinct product/code pairs. Count distinct identifiers for a
product total, rather than counting these evidence pairs.

```sparql
PREFIX dpp: <urn:dpp:kg:>
SELECT DISTINCT ?identifier ?code WHERE {
  VALUES ?source { <urn:dpp:kg:product-model:3252815300420> }
  ?source a dpp:ProductModel ; dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?code .
  ?model a dpp:ProductModel ; dpp:identifier ?identifier ;
    dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?code .
  FILTER (?model != ?source && REGEX(STR(?code), "\\S"))
}
ORDER BY ?identifier ?code
LIMIT 20
```

### Combined criteria on one component

For "a component with at least 50% cotton and some Lyocell", both fibres must
belong to the same `?component`. A cotton main part and a Lyocell lining do not
qualify. For product-wide independent criteria, separate component variables
are appropriate. Scalar thresholds belong to the same requested fibre record.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT DISTINCT ?identifier WHERE {
  ?model a dpp:ProductModel ; dpp:identifier ?identifier ; dpp:hasComponent ?component .
  ?component dpp:hasFibre ?cotton, ?lyocell .
  ?cotton dpp:fibreType "CO"^^xsd:string ; dpp:percentage ?percentage .
  ?lyocell dpp:fibreType "CLY"^^xsd:string .
  FILTER (?percentage >= 50 && STR(?identifier) != "3252815300420")
}
ORDER BY ?identifier
LIMIT 20
```
