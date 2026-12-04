---
name: query-dpp-compliance-and-lifecycle
description: Query DPP compliance, environmental-claim, registry, repair, resale, ownership-transfer, end-of-life, usage, and internal lifecycle evidence for F083-F096.
---

# Query DPP compliance and lifecycle

Use this skill with `answer-kg-questions` for natural-language compliance and
lifecycle questions. F083-F096 are internal coverage identifiers, not required
user input.

## Compliance evidence

Retrieve F083-F090 through selected `FieldAssertion -> definesField ->
FieldDefinition` evidence. Return field ID/name, raw value, subject identifier,
evidence view, governance, and source. Keep environmental claims paired with
their returned evidence URI or source; do not interpret a claim as verified
because it exists in the graph.

Do not infer CE status, conformity, EPD availability, registry publication, or
legal compliance from a missing field, a certificate, or a product category.

## Lifecycle and internal fields

Retrieve F091-F096 at the returned item, batch, model, or variant grain. Keep
each repair, resale, transfer, end-of-life, usage, or internal reference as an
independent returned record. Do not collapse multiple events into one event or
attach item-grain history to every variant of a model.

If no selected row exists, say that the selected evidence view contains no
value for the requested field. The field remains queryable when future imports
populate it.
