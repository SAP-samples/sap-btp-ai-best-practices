---
name: query-dpp-durability-and-care
description: Query DPP durability, repairability, size, care, and wash-temperature evidence for F064-F073. Use for stored product performance and care fields; use query-quality-reports for laboratory test detail.
---

# Query DPP durability and care

Use this skill with `answer-kg-questions` for natural-language durability and
care questions. F064-F073 are internal coverage identifiers, not required user
input.

## Stored DPP values

Retrieve F064-F073 through selected `FieldAssertion -> definesField ->
FieldDefinition` evidence at the requested view. Return the subject identifier,
field ID/name, raw value, governance, and source. Preserve ordinal grades,
intervals, units, and care-symbol strings without transforming them.

F071 is variant-grain when a size variant is returned. Do not attach one
variant's size to its whole model. Keep care and wash-temperature evidence
separate if their fields have distinct sources or derivations.

## Route laboratory detail correctly

For requests about a named laboratory report, test method, component, chemical,
physical test, colour-fastness test, raw result, reporting limit, or report
verdict, load `query-quality-reports` instead. Do not answer detailed test
questions from legacy F064-F068 field assertions.

If a selected durability or care field has no row, state that no value was
returned in the selected evidence view; do not substitute a quality-report row
or infer a consumer-care instruction.
