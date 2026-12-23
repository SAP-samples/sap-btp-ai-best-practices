"""Map cross-source product category, purchase-order, and supplier joins."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Mapping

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
    _assertions_for_fact,
    _is_deleted,
    _known_model_ids,
    _model_id,
    _number,
    _text,
)

def _map_zdpp_category_joins(
    import_id: str,
    records: list[_MappedRecord],
    contracts: Mapping[str, FieldContract],
    recorded_at: datetime,
    findings: list[ValidationFinding],
) -> list[FieldAssertion]:
    """Map authoritative ZDPP category and expected business-part structures."""

    assertions: list[FieldAssertion] = []
    known_models = _known_model_ids(records)
    mara_groups: dict[str, set[str]] = {}
    ekpo_groups: dict[str, set[str]] = {}
    zdpp_by_group: dict[str, list[_MappedRecord]] = {}
    for item in records:
        values = item.envelope.values
        if item.logical_source == "MARA":
            material = _text(values.get("Material#1"))
            group = _text(values.get("Material Group"))
            if material in known_models and group:
                mara_groups.setdefault(material, set()).add(group)
        elif item.logical_source == "EKPO" and not _is_deleted(
            values.get("Deletion Indicator")
        ):
            model = _model_id(values.get("Cross-plant CM") or values.get("Material#1"))
            group = _text(values.get("Material Group"))
            if model in known_models and group:
                ekpo_groups.setdefault(model, set()).add(group)
        elif item.logical_source == "ZDPP_MATKL_MP":
            group = _text(values.get("Material Group"))
            if group:
                zdpp_by_group.setdefault(group, []).append(item)

    for model in sorted(known_models):
        mara = mara_groups.get(model, set())
        ekpo = ekpo_groups.get(model, set())
        if len(mara) > 1 or len(ekpo) > 1 or (mara and ekpo - mara):
            evidence = next(
                (
                    item
                    for item in records
                    if item.logical_source in {"MARA", "EKPO"}
                    and _model_id(
                        item.envelope.values.get("Cross-plant CM")
                        or item.envelope.values.get("Material#1")
                    )
                    == model
                ),
                None,
            )
            findings.append(
                ValidationFinding.create(
                    import_id,
                    FindingSeverity.ERROR,
                    "MATERIAL_GROUP_MISMATCH",
                    (
                        f"Model {model} has conflicting MARA/EKPO material groups: "
                        f"MARA={sorted(mara)}, EKPO={sorted(ekpo)}."
                    ),
                    snapshot_id=evidence.snapshot.snapshot_id if evidence else None,
                    record_id=evidence.record.record_id if evidence else None,
                )
            )
            continue
        material_group = next(iter(mara or ekpo), None)
        category_rows = zdpp_by_group.get(material_group or "", [])
        if material_group is None or not category_rows:
            continue
        counts = {
            int(count)
            for item in category_rows
            if (count := _number(
                item.envelope.values.get("number of parts Multipart")
            )) is not None
        }
        if len(counts) != 1:
            first = category_rows[0]
            findings.append(
                ValidationFinding.create(
                    import_id,
                    FindingSeverity.ERROR,
                    "ZDPP_EXPECTED_PART_COUNT_CONFLICT",
                    f"Material group {material_group} has inconsistent expected part counts.",
                    snapshot_id=first.snapshot.snapshot_id,
                    record_id=first.record.record_id,
                )
            )
            continue
        parts = sorted(
            {
                (
                    _text(item.envelope.values.get("Multipart")) or "",
                    _text(item.envelope.values.get("Multipart Text")) or "",
                )
                for item in category_rows
            },
            key=lambda part: (int(part[0]) if part[0].isdigit() else 10**9, part),
        )
        value = {
            "material_group": material_group,
            "expected_part_count": next(iter(counts)),
            "parts": [
                {"position": position, "description": description}
                for position, description in parts
            ],
        }
        category_labels = {description for _, description in parts if description}
        if len(category_labels) != 1:
            first = category_rows[0]
            findings.append(
                ValidationFinding.create(
                    import_id,
                    FindingSeverity.WARNING,
                    "F015_CATEGORY_LABEL_AMBIGUOUS",
                    (
                        f"Material group {material_group} has no single source "
                        f"category label: {sorted(category_labels)}."
                    ),
                    snapshot_id=first.snapshot.snapshot_id,
                    record_id=first.record.record_id,
                )
            )
            continue
        category_label = next(iter(category_labels))
        for category_row in category_rows:
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=category_row,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=model,
                    field_id="F015",
                    base_view=ViewKind.CURRENT,
                    value=field_value(category_label, value),
                    raw_value=category_row.envelope.values,
                    rule_version=f"{MAPPING_VERSION}:zdpp-category-v1",
                    match_method=(
                        "join:MARA.MaterialGroup>ZDPP_MATKL_MP"
                        if mara
                        else "join:EKPO.MaterialGroup>ZDPP_MATKL_MP:fallback"
                    ),
                    governance=GovernanceStatus.APPROVED,
                )
            )
    return assertions

def _unique_join_index(
    import_id: str,
    records: list[_MappedRecord],
    logical_source: str,
    key_column: str,
    value_columns: tuple[str, ...],
    findings: list[ValidationFinding],
    *,
    include: Callable[[_MappedRecord], bool] | None = None,
) -> dict[str, _MappedRecord]:
    """Index join records by key, dropping keys whose rows disagree.

    A join key (purchasing info record, purchase order, supplier) must map to
    one value. Before, a dict comprehension silently kept the last row, so a
    duplicated key with different values produced an APPROVED fact from an
    arbitrary row (finding #10). Now a key whose rows differ in any of
    ``value_columns`` is left out of the index (its joined facts are skipped)
    and reported as a WARNING finding ``AMBIGUOUS_JOIN_KEY``. Exact duplicates
    keep the previous behaviour (the last row is used).

    Args:
        import_id: Import the findings belong to.
        records: All mapped records of the import.
        logical_source: Source table to index (for example ``"EKKO"``).
        key_column: Column holding the join key.
        value_columns: Columns the joined facts read.
        findings: Import findings, extended in place.
        include: Optional extra row filter.

    Returns:
        Key -> the record to join.
    """

    groups: dict[str, list[_MappedRecord]] = {}
    for item in records:
        if item.logical_source != logical_source or (include and not include(item)):
            continue
        key = _text(item.envelope.values.get(key_column))
        if key:
            groups.setdefault(key, []).append(item)
    index: dict[str, _MappedRecord] = {}
    for key, items in groups.items():
        distinct = {
            tuple(_text(item.envelope.values.get(column)) for column in value_columns)
            for item in items
        }
        if len(distinct) > 1:
            findings.append(
                ValidationFinding.create(
                    import_id,
                    FindingSeverity.WARNING,
                    "AMBIGUOUS_JOIN_KEY",
                    (
                        f"{logical_source} {key_column} {key!r} has {len(distinct)} "
                        f"different values for {', '.join(value_columns)}; facts joined "
                        "through it are skipped."
                    ),
                    snapshot_id=items[0].snapshot.snapshot_id,
                    record_id=items[0].record.record_id,
                )
            )
            continue
        index[key] = items[-1]
    return index


def _map_s4_joins(
    import_id: str,
    records: list[_MappedRecord],
    contracts: Mapping[str, FieldContract],
    recorded_at: datetime,
    findings: list[ValidationFinding] | None = None,
) -> list[FieldAssertion]:
    """Map documented PO-origin and supplier joins outside source adapters.

    Args:
        import_id: Import identifier.
        records: All mapped records of the import.
        contracts: Field contracts by id.
        recorded_at: Ingestion timestamp.
        findings: Import findings; ambiguous join keys are reported here.

    Returns:
        Origin (F053), manufacturer name (F055) and country (F057) assertions.
    """

    findings = findings if findings is not None else []
    assertions: list[FieldAssertion] = []
    ekpo = [
        item
        for item in records
        if item.logical_source == "EKPO"
        and not _is_deleted(item.envelope.values.get("Deletion Indicator"))
    ]
    eina_by_info = _unique_join_index(
        import_id, records, "EINA", "Purchasing Info Rec.", ("Ctry/Reg. of Origin",), findings
    )
    ekko_by_po = _unique_join_index(
        import_id, records, "EKKO", "Purchasing Document", ("Supplier",), findings
    )
    lfa1_by_supplier = _unique_join_index(
        import_id, records, "LFA1", "Supplier", ("Name#1", "Country/Region Key#1"), findings
    )
    wl_by_po = {
        key: _text(item.envelope.values.get("Ref. to other suplr"))
        for key, item in _unique_join_index(
            import_id,
            records,
            "EKPA",
            "Purchasing Document",
            ("Ref. to other suplr",),
            findings,
            include=lambda item: _text(item.envelope.values.get("Partner Function")) == "WL",
        ).items()
    }

    for item in ekpo:
        values = item.envelope.values
        subject = _model_id(values.get("Cross-plant CM") or values.get("Material#1"))
        info_record = _text(values.get("Purchasing Info Rec."))
        eina = eina_by_info.get(info_record)
        if eina is not None:
            origin = eina.envelope.values.get("Ctry/Reg. of Origin")
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=eina,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F053",
                    base_view=ViewKind.CURRENT,
                    value=origin,
                    raw_value=origin,
                    match_method="join:EKPO.PurchasingInfoRecord=EINA",
                )
            )

        purchase_order = _text(values.get("Purchasing Document"))
        ekko = ekko_by_po.get(purchase_order)
        ordering_supplier = (
            _text(ekko.envelope.values.get("Supplier")) if ekko else None
        )
        manufacturer = wl_by_po.get(purchase_order) or ordering_supplier
        supplier = lfa1_by_supplier.get(manufacturer)
        if supplier is None:
            continue
        fallback = purchase_order not in wl_by_po
        name = supplier.envelope.values.get("Name#1")
        country = supplier.envelope.values.get("Country/Region Key#1")
        for field_id, value in (("F055", name), ("F057", country)):
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=supplier,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id=field_id,
                    base_view=ViewKind.CURRENT,
                    value=value,
                    raw_value=value,
                    match_method=(
                        "join:EKPA.WL>LFA1"
                        if not fallback
                        else "join:EKKO.Supplier>LFA1:fallback"
                    ),
                    confidence=1.0 if not fallback else 0.8,
                    inferred=fallback,
                )
            )
    return assertions
