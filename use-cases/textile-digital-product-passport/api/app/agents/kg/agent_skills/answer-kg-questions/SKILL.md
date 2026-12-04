---
name: answer-kg-questions
description: SPARQL-fallback safety and routing contract. Load only before query_knowledge_graph, then load the smallest matching DPP or quality-report workflow skill.
---

# Answer DPP KG questions

Load this skill before the first `query_knowledge_graph` call. Then load exactly
one matching workflow skill before querying; load a second workflow only when
the user genuinely combines domains.

## Route the question

Never require a user to supply an FXXX code. Route from their natural-language
intent, then map that wording to the active `FieldDefinition` name and
definition. Treat field IDs only as internal query keys and never lead the
answer with them unless the user explicitly asks for the code.

- Product identity, brand, category, passport metadata, or a generic DPP field:
  `query-dpp-product-profile`.
- Fibres, components, recycled/renewable content, or chemical declarations:
  `query-dpp-materials-and-chemicals`.
- PCF, CO2, water, energy, PEF, or other environmental performance:
  `query-dpp-environmental-performance`.
- Origin, supplier, facility, processing, certification, or label:
  `query-dpp-traceability-and-certifications`.
- Stored durability, size, care, or wash-temperature field: `query-dpp-durability-and-care`.
- Repair, take-back, end of life, circularity, or recyclability:
  `query-dpp-circularity`.
- Compliance document, environmental claim, registry, repair event, resale, or
  lifecycle record: `query-dpp-compliance-and-lifecycle`.
- Laboratory report, test verdict, chemical, physical, colour-fastness,
  sample, component, method, or raw quality result: `query-quality-reports`.

## Query contract

- Use `get_related_products` for general related-product similarity. For a
  specific material/value, another DPP field, or combined criteria, load the
  relevant workflow skills and use `query_knowledge_graph`. Use only successful
  tool evidence in the answer.
- Send exactly one read-only `SELECT`, without `FROM`, `GRAPH`, `SERVICE`, an
  update verb, or a subquery. The server pins the active graphs and caps results.
- Wrap every full IRI in angle brackets (`<urn:dpp:kg:...>`), including
  inside `VALUES`. A bare `urn:...` token is parsed as a prefixed name and the
  safety guard rejects it as an unknown ontology term.
- Spend at most five calls, including errors. Preserve the fifth for repair or a
  required independent grain; do not repeat successful queries.
- Add a stable `ORDER BY` to detail queries. Keep identifiers and sources needed
  to preserve the business grain, but never expose internal assertion, revision,
  observation, or graph IRIs.
- Treat a row-cap warning, or a result with 100 rows, as incomplete. Narrow or
  page it before making a completeness-dependent claim.
- Treat an empty successful result as evidence that the exact requested
  relationship or selected field/view has no row. Do not call the field
  unsupported or globally absent.

## Aggregate in SPARQL, never by hand

When the user asks for a total, count, average, minimum, or maximum over many
rows, compute it inside the single `SELECT` with a SPARQL aggregate rather than
fetching rows and adding them yourself. Use `(SUM(?value) AS ?total)`,
`(COUNT(DISTINCT ?item) AS ?count)`, or `AVG`/`MIN`/`MAX`, and add `GROUP BY`
when the user wants a per-key breakdown. The graph is the source of truth for
the arithmetic; a hand-summed answer is not grounded evidence.

- Keep the aggregate top-level. One `SELECT`, no subquery, and no `GRAPH`,
  `FROM`, or `SERVICE`, exactly as the query contract requires.
- Only aggregate values that share one unit and one field. Co-select the unit
  and never sum across mixed units; report the values separately instead.
- A scalar aggregate without `GROUP BY` returns a single row and is always
  within the cap. A `GROUP BY` that reaches the row cap (100 rows or a row-cap
  warning) is incomplete: narrow or page it before claiming a complete total.
- Present the result as a computed total, stating the scope, grain, unit, and
  the number of rows summed. Report the returned decimal exactly; do not add
  precision the source values do not have.

## Evidence views

- Cross-DPP discovery defaults to the **current portfolio**, even when the
  screen context is `differences`. An explicit user source/view request takes
  precedence. Product-specific questions retain their supplied view.
- For `current`, prefer explicit current business paths. Use selected
  `FieldAssertion` evidence only when no business path models the fact.
- For `printed_label`, query selected assertion evidence for that view. Do not
  substitute current S/4/CDS evidence.
- For `differences`, retain each returned value with its evidence family and
  source; report a conflict instead of selecting a winner.
- Resolve a supplied subject as the default focus, but do not apply it when the
  user explicitly asks for a comparison or broader search.

## Answer contract

State the tested scope, field/view, grain, and source when returned. Preserve
raw lab notation and exact decimal strings. Do not infer a missing fact from a
generic label, a certificate, a count, or the user's wording.

## Matching across products

Anchor every match to `ProductModel`/`ProductVariant`, its `identifier`, and the
requested field or relationship. An arbitrary triple containing a word does
not identify which product has that fact. Use business paths for structured
facts and `assertionSubject/definesField/assertionValue` for scalar fields.
`FieldDefinition` uses `dpp:identifier`; assertions use `dpp:fieldId`.
Resolve natural field names through metadata, without restricting discovery to
the workflow's usual field range. Serialized JSON substring matches cannot
prove component, supplier, certificate, or transaction relationships. If a
field has no recorded value or usable semantic key, state that limitation.

Require **all** requested conditions unless the user asks for alternatives.
Reuse the same component, fibre, variant, or transaction variable when the
conditions must hold on that same record. Separate independent one-to-many
detail retrievals to avoid Cartesian counts. Match stored keys exactly; only
resolve user-entered names case-insensitively before comparing recorded keys.

Use at most three retrieval calls for a straightforward discovery: matching
count, missing-data coverage, then a stable detail page. Count DISTINCT product
identifiers, not fibres, components, assertions, or source rows. Exclude the
focus for "other" requests. Always retrieve relevant key coverage and the
population, even for zero matches. Independently verify name-to-key resolution
for named values (`resolvedCodes` in fibre examples). Unresolved names or missing
focus keys mean unknown matching, never a verified zero. Skip the detail page
only when the resolved match count is zero.
Report missing values separately from recorded nonmatches. Claim a complete
list only when the independent
match count equals the distinct identifiers actually visible in model content.
The tool retains full artifacts but shows at most 20 evidence rows; heed
`omitted_evidence_rows` even if the server query returned fewer than 100 rows.
Return a bounded result and limitations when counts or pages cannot be verified.

In HANA coverage queries, bind an identifier inside each OPTIONAL with an
actual `?model dpp:identifier ?coveredIdentifier` triple. Do not alias an
outer-only identifier with BIND inside OPTIONAL or invent an unbound variable
as an IF branch: HANA rejects those patterns. Guard optional metadata filters
with BOUND. Use `rdfs:label`, never `dpp:label`.

### Portfolio population

```sparql
PREFIX dpp: <urn:dpp:kg:>
SELECT (COUNT(DISTINCT ?identifier) AS ?totalModels) WHERE {
  ?model a dpp:ProductModel ; dpp:identifier ?identifier .
}
LIMIT 100
```

### Zero-match coverage

After resolving a requested fibre to its code (here `VI`), count matches and
coverage independently from details. `withFibre` means a nonblank recorded
fibre code; `otherModels - withFibre` is missing composition, not a negative
match. Report zero recorded matches with that coverage. Replace the focus/code.

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT (COUNT(DISTINCT ?identifier) AS ?otherModels)
       (COUNT(DISTINCT ?coveredIdentifier) AS ?withFibre)
       (COUNT(DISTINCT ?matchingIdentifier) AS ?matches) WHERE {
  ?model a dpp:ProductModel ; dpp:identifier ?identifier .
  FILTER (STR(?identifier) != "3252815300420")
  OPTIONAL {
    ?model dpp:identifier ?coveredIdentifier ;
      dpp:hasComponent/dpp:hasFibre/dpp:fibreType ?code .
    FILTER (isLiteral(?code) && REGEX(STR(?code), "\\S"))
  }
  OPTIONAL {
    ?model dpp:identifier ?matchingIdentifier ;
      dpp:hasComponent/dpp:hasFibre/dpp:fibreType "VI"^^xsd:string .
  }
}
LIMIT 100
```
