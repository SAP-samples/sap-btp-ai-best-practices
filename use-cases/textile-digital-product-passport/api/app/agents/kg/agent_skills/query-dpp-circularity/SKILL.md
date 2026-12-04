---
name: query-dpp-circularity
description: Query DPP repair, end-of-life, circularity, and recyclability evidence for F074-F082. Use for repair, disassembly, resale, take-back, EPR, destruction-ban, and recyclability questions.
---

# Query DPP circularity

Use this skill with `answer-kg-questions` for natural-language circularity and
recyclability questions. F074-F082 are internal coverage identifiers, not
required user input.

## Stored circularity fields

Query selected field assertions for F074, F075, F078-F082 and return field
ID/name, value, subject grain, governance, and source. Query F076/F077 first;
when a selected stored value exists, report it as stored DPP evidence rather
than replacing it with an inference.

## Recyclability fallback

When current F076/F077 have no selected value, infer only under
`recyclability-inference-v3`. Do not run the fallback for `printed_label`
or `differences` views.

1. Query the explicit model category, material group, BOM identity/selection
   date, and every current physical component restricted to
   `dpp:componentSourceSystem "STPO"`.
2. Return item number, material, English description, material group,
   quantity/unit, textile-declaration flag, recyclability inclusion, and source
   for every component. Preserve excluded components as evidence. Assess only
   rows where `dpp:componentIncludedInRecyclability true`; report `false` rows
   as excluded and missing classifications separately.
3. Query qualified fibre composition separately; never join it to BOM rows.

Return exactly one result:

- `likely not recyclable`: explicit jacket, mixed qualified composition, or a
  source-described disqualifying/non-textile component.
- `likely recyclable`: explicit T-shirt, complete single-component physical BOM,
  and one qualified fibre at 100%.
- `indeterminate`: any missing classification, uncatalogued, opaque, capped, or
  ambiguous input.

Treat `T-SHIRT`, `T SHIRT`, and `TSHIRT` as T-shirts and `JACKE`/`JACKET` as
jackets. Do not treat `PULLOVER`, a raw group code, or multiple opaque SAP
component IDs as decisive. State that a fallback is an inference, cite its
category and eligible/excluded component inputs, and name
`recyclability-inference-v3`.

Do not claim packaging is absent: STPO can contain packaging/polybag materials.
The application consumes the stored recycled-weight CDS observation and does
not recalculate product weight from these component rows.
