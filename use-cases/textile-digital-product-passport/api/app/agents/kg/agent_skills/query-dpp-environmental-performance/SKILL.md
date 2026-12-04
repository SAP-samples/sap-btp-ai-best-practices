---
name: query-dpp-environmental-performance
description: Query DPP environmental-performance evidence for F038-F052. Use for PCF, CO2, transport, water, energy, microplastic, air or water emissions, land use, and PEF questions.
---

# Query DPP environmental performance

Use this skill with `answer-kg-questions` for natural-language environmental
questions. F038-F052 are internal coverage identifiers, not required user input.

## PCF and CO2

For a broad question such as "which products have carbon information", use
the deterministic `get_carbon_footprint_coverage` tool. It returns one complete
row per product model with its covered variant and purchase-order-item counts;
do not enumerate raw purchase-order items and then infer that the first
returned model is the complete answer.

For current carbon evidence, use the explicit path
`ProductModel -> hasVariant -> appearsOn -> PurchaseOrderItem -> belongsToOrder`.
Return the variant, PO, item, material/product/upstream/downstream/total tonnes,
`STR(?kgCO2ePerGarment)`, quantity/unit, transport mode, methodology, reference
year, governance, and source. Keep every value at PO-item grain.

`kgCO2ePerGarment` is available only when the source order unit is `PC` and is
calculated as `CO2_TON * 1000 / Order Quantity`. For any other unit, retain and
report the source tonnes, quantity, and unit but state that no per-garment value
was produced.

Never present an invented model-level aggregate as if it were a stored source
value, display a rounded decimal as exact, or sum values across mixed units.
`GHG Protocol Product` is the configured default methodology, not a universal
fact. Identical observed items may be described as sharing a value but do not
silently become a stored model-level aggregate.

## Compute a requested emission total

When the user explicitly asks for a total across PO items (for all items in a
purchase order, for all PO items of a material or product model, or per some
key), let the graph compute it with a `SUM` aggregate over the raw tonnes
field, and present the result as a computed total. State the scope, the grain
(PO item), the unit (tonnes), and the number of items summed.

- Sum only the raw tonnes fields (`co2TotalTonnes`, or a specific component such
  as `co2MaterialTonnes`), which share the unit tonnes. Never `SUM`
  `kgCO2ePerGarment` across items: it is a per-item value defined only for order
  unit `PC`. If a per-garment roll-up is requested, aggregate the tonnes and
  state that no summed per-garment value exists.
- Keep the aggregate top-level: one `SELECT`, no subquery, no `GRAPH`/`FROM`.
- Group by `?sourceSystem` so the total stays tied to its provenance; a single
  source yields a single total row. Treat a result at the row cap as incomplete.

Use a pattern equivalent to this total for all PO items of one product model:

```sparql
PREFIX dpp: <urn:dpp:kg:>
SELECT (SUM(?itemTotal) AS ?totalCo2Tonnes) (COUNT(?item) AS ?itemCount)
  ?sourceSystem WHERE {
  VALUES ?model { <urn:dpp:kg:product-model:MODEL-ID> }
  ?model dpp:hasVariant ?variant .
  ?variant dpp:appearsOn ?item .
  ?item dpp:co2TotalTonnes ?itemTotal .
  OPTIONAL { ?item dpp:co2Source ?snapshot .
    ?snapshot dpp:sourceSystem ?sourceSystem }
}
GROUP BY ?sourceSystem
ORDER BY ?sourceSystem
```

For all items in one purchase order, replace the model traversal with
`?item dpp:belongsToOrder <urn:dpp:kg:purchase-order:PO-ID> ;
dpp:co2TotalTonnes ?itemTotal .`. Wrap every full IRI in `<...>`, including
inside `VALUES`; a bare `urn:dpp:kg:...` token is rejected by the safety
guard as an unknown ontology term.

Do not infer the deferred kWh/CO2 matrix: its source, fields, units, and grain
have not been supplied.

## Other environmental fields

For F041-F052, use selected field-assertion evidence at the requested view,
returning field ID/name, value, unit where present, governance, and source.
Do not invent water, energy, PEF, microplastic, air, or water-emission values
when no selected row exists.
