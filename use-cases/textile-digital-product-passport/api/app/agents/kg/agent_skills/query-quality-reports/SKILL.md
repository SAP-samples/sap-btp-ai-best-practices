---
name: query-quality-reports
description: Query laboratory quality-report evidence safely. Use for report metadata, samples, components, verdicts, methods, chemical, physical, colour-fastness, and raw quality-observation questions.
---

# Query quality reports

Use this skill with `answer-kg-questions` for laboratory evidence. Raw report
strings are authoritative: preserve `n.d.`, inequalities, intervals, grades,
units, reporting limits, and verdicts without converting them into invented
numbers or pass/fail claims.

## Scope an article precisely

For an eight-digit article, first discover only matching `dpp:ProductModel` and
`dpp:ProductVariant` identifiers with `STRSTARTS(?identifier, "article")`, in
stable order. Then use `Sample -> represents` to find linked reports. Do not
discover by `Sample.articleNumber` or `Sample.materialId` as a fallback, and do
not expand scope to other products represented by the same sample.

The report may apply to multiple products through its sample. Mention that
relationship when useful, but keep the answer scoped to the originally matched
article products unless the user asks for the broader sample scope.

## Default: complete overview

For “tell me about the quality tests”, retrieve report metadata and verdicts
plus grouped coverage in one aggregate query. Group by report and observation
kind/family/type/attribute, and use `COUNT(DISTINCT ?observation)`; this avoids
the product-to-observation fan-out. Return report number/date, relevant report
verdicts, exact counts by observation kind, and tested families/types. Do not
retrieve raw observations by default.

Use a pattern equivalent to:

```sparql
PREFIX dpp: <urn:dpp:kg:>
SELECT ?report ?reportNumber ?kind ?family ?testType
  (COUNT(DISTINCT ?observation) AS ?count) WHERE {
  VALUES ?product { <resolved-product-IRIs> }
  ?sample dpp:represents ?product .
  ?report dpp:hasSample ?sample ; dpp:reportNumber ?reportNumber .
  OPTIONAL { ?observation dpp:observationOf ?report ;
    dpp:observationKind ?kind .
    OPTIONAL { ?observation dpp:testFamily ?family }
    OPTIONAL { ?observation dpp:testType ?testType } }
}
GROUP BY ?report ?reportNumber ?kind ?family ?testType
ORDER BY ?reportNumber ?kind ?family ?testType
```

Select report verdict fields in this query and add them to `GROUP BY`. Counts
and coverage establish report-level scope; they do not establish every raw
value or every component-level statement.

## Retrieve requested detail deterministically

Only fetch raw observations for a named family/kind or an explicit full-detail
request. Query observations directly from the selected report; never join that
query back to products or samples. Return observation kind, family/type,
substance/attribute, raw value, qualifier, reporting limit, unit, verdict,
component, and method. Order by `STR(?observation)` and use the aggregate count
as the expected cardinality.

### Filter by family, never by substance text

When the user names a test family or acronym (APEO, azo dyes, formaldehyde,
PFAS, phthalates), filter on `dpp:testFamily`, not on `dpp:substance` text. The
member substances of a panel do not contain the family acronym: an APEO panel
reports `Nonylphenol (NP)`, `Octylphenol (OP)`, `Heptylphenol (HpP)`, and
calculated sums, and only one row happens to contain the string `NPEO`. A
`CONTAINS(?substance, "apeo")` filter therefore silently drops almost the whole
panel and yields a partial, misleading answer. Match the family value
case-insensitively (`LCASE(STR(?testFamily))`) and return every row for that
family. Only fall back to a substance-text filter when the user names a single
specific substance rather than a family.

### Make the family-detail query self-contained

Co-select the report verdicts and lab label in the detail query so one pass
answers the question without a separate metadata call. Do not report a family
panel while omitting the report's `totalAssessment`, `chemicalTestsVerdict`, or
performing lab. Use a pattern equivalent to:

```sparql
PREFIX dpp: <urn:dpp:kg:>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?observation ?family ?testType ?substance ?rawValue ?qualifier
  ?reportingLimit ?unit ?verdict ?compCode ?compDesc ?methodText
  ?reportNumber ?totalAssessment ?chemicalTestsVerdict ?labLabel WHERE {
  VALUES ?report { <urn:dpp:kg:quality-report:REPORT-NUMBER> }
  ?report dpp:reportNumber ?reportNumber .
  OPTIONAL { ?report dpp:totalAssessment ?totalAssessment }
  OPTIONAL { ?report dpp:chemicalTestsVerdict ?chemicalTestsVerdict }
  OPTIONAL { ?report dpp:performedByLab ?lab . OPTIONAL { ?lab rdfs:label ?labLabel } }
  ?observation dpp:observationOf ?report ; dpp:testFamily ?family .
  FILTER(LCASE(STR(?family)) = "apeo")
  OPTIONAL { ?observation dpp:testType ?testType }
  OPTIONAL { ?observation dpp:substance ?substance }
  OPTIONAL { ?observation dpp:rawValue ?rawValue }
  OPTIONAL { ?observation dpp:qualifier ?qualifier }
  OPTIONAL { ?observation dpp:reportingLimit ?reportingLimit }
  OPTIONAL { ?observation dpp:unit ?unit }
  OPTIONAL { ?observation dpp:verdict ?verdict }
  OPTIONAL { ?observation dpp:observedComponent ?comp .
    OPTIONAL { ?comp dpp:componentCode ?compCode }
    OPTIONAL { ?comp dpp:componentDescription ?compDesc } }
  OPTIONAL { ?observation dpp:usesMethod ?m . OPTIONAL { ?m dpp:methodText ?methodText } }
}
ORDER BY STR(?observation)
```

Replace the report number and the family literal. Wrap every full IRI in `<...>`
inside `VALUES`; a bare `urn:dpp:kg:...` token is rejected by the safety
guard as an unknown ontology term.

For an explicit all-observation request, use one detail call per known kind
(`chemical`, `colour_fastness`, `physical`) after the overview. Make an “all”
claim only when every expected kind has a count below 100, every partition
returns exactly its aggregate count, and none is capped. Otherwise return the
complete overview, describe only uncapped requested detail, and ask the user to
narrow the report/family/component. Never claim that all results are `n.d.`,
below a limit, or on one component from counts or a capped subset.
