"""Map product carbon-footprint source records into DPP assertions."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Mapping

from app.kg.domain import (
    FieldAssertion,
    FieldContract,
    FindingSeverity,
    GovernanceStatus,
    ValidationFinding,
    ViewKind,
)
from app.kg.field_values import field_value

from app.kg.mapping.common import (
    MAPPING_VERSION,
    _MappedRecord,
    _add_finding_once,
    _assertions_for_fact,
    _canonical,
    _decimal,
    _is_deleted,
    _number,
    _text,
)


def map_footprint_records(
    import_id: str,
    records: list[_MappedRecord],
    contracts: Mapping[str, FieldContract],
    recorded_at: datetime,
    findings: list[ValidationFinding],
) -> list[FieldAssertion]:
    """Map PO-grained carbon-footprint observations without model rollups."""

    assertions: list[FieldAssertion] = []
    emitted_findings: set[tuple[str, str]] = set()
    ekpo_groups: dict[tuple[str, str], list[_MappedRecord]] = {}
    for item in records:
        values = item.envelope.values
        if item.logical_source != "EKPO" or _is_deleted(
            values.get("Deletion Indicator")
        ):
            continue
        key = (
            _text(values.get("Purchasing Document")),
            _text(values.get("Material#1")),
        )
        if all(key):
            ekpo_groups.setdefault(key, []).append(item)
    exact_ekpo = {
        key: items[0] for key, items in ekpo_groups.items() if len(items) == 1
    }
    ekko_by_po = {
        _text(item.envelope.values.get("Purchasing Document")): item
        for item in records
        if item.logical_source == "EKKO"
        and _text(item.envelope.values.get("Purchasing Document"))
    }

    for mapped in records:
        if mapped.logical_source != "CO2_SCOPE3":
            continue
        values = mapped.envelope.values
        source = mapped.logical_source
        subject = _text(values.get("Material"))
        purchase_order = _text(values.get("Purchase Order"))
        co2_columns = (
            "CO2_MATERIAL_TON",
            "CO2_PRODUCT_TON",
            "CO2_TRANSPORT_UPSTREAM_TON",
            "CO2_TRANSPORT_DOWNSTREAM_TON",
            "CO2_TON",
        )
        decimals = {column: _decimal(values.get(column)) for column in co2_columns}
        footprint = _number(decimals["CO2_TON"])
        quantity = _number(values.get("Order Quantity"))
        order_unit = _text(values.get("Order Unit"))
        kg_per_garment = (
            _number(
                Decimal(str(footprint))
                * Decimal("1000")
                / Decimal(str(quantity))
            )
            if (
                footprint is not None
                and quantity not in (None, 0)
                and (order_unit or "").upper() == "PC"
            )
            else None
        )
        if order_unit is not None and order_unit.upper() != "PC":
            findings.append(
                ValidationFinding.create(
                    import_id,
                    FindingSeverity.WARNING,
                    "PCF_ORDER_UNIT_UNSUPPORTED",
                    (
                        f"Order unit {order_unit!r} is retained as source "
                        "evidence without a per-garment CO2 value."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                    record_id=mapped.record.record_id,
                )
            )
        components = [decimals[column] for column in co2_columns[:-1]]
        if (
            decimals["CO2_TON"] is not None
            and all(value is not None for value in components)
            and abs(
                sum(components, Decimal("0")) - decimals["CO2_TON"]
            )
            > Decimal("0.000000001")
        ):
            findings.append(
                ValidationFinding.create(
                    import_id,
                    FindingSeverity.WARNING,
                    "PCF_COMPONENT_TOTAL_MISMATCH",
                    (
                        "CO2_TON does not equal the four source components; "
                        "the source total was retained unchanged."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                    record_id=mapped.record.record_id,
                )
            )
        po_item = exact_ekpo.get((purchase_order, subject))
        item_number = (
            _text(po_item.envelope.values.get("Item#1")) if po_item else None
        )
        purchase_order_date = values.get("Purchase Order Date")
        reference_year = (
            purchase_order_date.year
            if isinstance(purchase_order_date, (date, datetime))
            else _number(values.get("PURCHASEORDERDATEYEAR"))
        )
        ekko = ekko_by_po.get(purchase_order)
        ekko_date = None
        if ekko is not None:
            ekko_date = ekko.envelope.values.get(
                "Created On"
            ) or ekko.envelope.values.get("Document Date")
        primary_po_date = (
            purchase_order_date.date()
            if isinstance(purchase_order_date, datetime)
            else purchase_order_date
        )
        comparison_po_date = (
            ekko_date.date() if isinstance(ekko_date, datetime) else ekko_date
        )
        if (
            isinstance(purchase_order_date, (date, datetime))
            and isinstance(ekko_date, (date, datetime))
            and primary_po_date != comparison_po_date
        ):
            _add_finding_once(
                findings,
                emitted_findings,
                import_id=import_id,
                code="PCF_PO_DATE_MISMATCH",
                message=(
                    "The CO2 export purchase-order date differs from EKKO; "
                    "the CO2 export date remains primary for PCF evidence."
                ),
                snapshot_id=mapped.snapshot.snapshot_id,
            )
        if subject and footprint is not None:
            footprint_value = {
                "purchase_order": purchase_order,
                "variant_material": subject,
                "item_number": item_number,
                "co2_material_ton": _number(decimals["CO2_MATERIAL_TON"]),
                "co2_product_ton": _number(decimals["CO2_PRODUCT_TON"]),
                "co2_transport_upstream_ton": _number(
                    decimals["CO2_TRANSPORT_UPSTREAM_TON"]
                ),
                "co2_transport_downstream_ton": _number(
                    decimals["CO2_TRANSPORT_DOWNSTREAM_TON"]
                ),
                "co2_ton": footprint,
                "transport_mode": _text(values.get("TRANSPORTMODE_LABEL")),
                "order_quantity": quantity,
                "order_unit": order_unit,
                "kg_co2e_per_garment": kg_per_garment,
                "purchase_order_date": _canonical(purchase_order_date),
                "reference_year": reference_year,
                "methodology": "GHG Protocol Product",
                "source": "CO2_SCOPE3",
            }
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F038",
                    base_view=ViewKind.CURRENT,
                    value=field_value(kg_per_garment, footprint_value),
                    raw_value={column: values.get(column) for column in co2_columns},
                    unit="kg CO2e / garment",
                    governance=(
                        GovernanceStatus.APPROVED
                        if kg_per_garment is not None
                        else GovernanceStatus.CANDIDATE
                    ),
                    match_method="direct_po_material_item_result",
                )
            )
            for field_id, value, inferred, rule in (
                (
                    "F039",
                    {
                        "purchase_order": purchase_order,
                        "variant_material": subject,
                        "item_number": item_number,
                        "methodology": footprint_value["methodology"],
                    },
                    True,
                    "pcf-methodology-v2",
                ),
                (
                    "F040",
                    {
                        "purchase_order": purchase_order,
                        "variant_material": subject,
                        "item_number": item_number,
                        "reference_year": reference_year,
                    },
                    False,
                    "pcf-reference-year-v1",
                ),
            ):
                assertions.extend(
                    _assertions_for_fact(
                        import_id=import_id,
                        mapped=mapped,
                        contracts=contracts,
                        recorded_at=recorded_at,
                        subject_id=subject,
                        field_id=field_id,
                        base_view=ViewKind.CURRENT,
                        value=(
                            field_value(
                                value.get("methodology")
                                if field_id == "F039"
                                else value.get("reference_year"),
                                value,
                            )
                            if field_id == "F039" or reference_year is not None
                            else None
                        ),
                        raw_value=purchase_order_date,
                        rule_version=f"{MAPPING_VERSION}:{rule}",
                        match_method=(
                            "configured_client_default_methodology"
                            if inferred
                            else "derived_year_from_purchase_order_date"
                        ),
                        inferred=inferred,
                        governance=GovernanceStatus.APPROVED,
                    )
                )
            _add_finding_once(
                findings,
                emitted_findings,
                import_id=import_id,
                code="PCF_VARIANT_GRANULARITY",
                message=(
                    "PCF is retained at variant material/PO grain, published "
                    "only on a matching PO item, and not rolled up to model level."
                ),
                snapshot_id=mapped.snapshot.snapshot_id,
            )
        continue
    return assertions
