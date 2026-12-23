"""Map direct SAP product and recycling records into DPP assertions."""

from __future__ import annotations

from datetime import datetime
from typing import Mapping

from app.kg.domain import (
    FieldAssertion,
    FieldContract,
    GovernanceStatus,
    ValidationFinding,
    ViewKind,
)
from app.kg.field_values import field_value

from app.kg.mapping.common import (
    CN_CODE,
    MAPPING_VERSION,
    _MappedRecord,
    _add_finding_once,
    _assertions_for_fact,
    _brand_identity,
    _care_indexes,
    _decoded_care,
    _is_deleted,
    _known_model_ids,
    _mara_care_codes,
    _model_id,
    _number,
    _text,
    _wash_temperature,
)


def _active_cn_codes(records: list[_MappedRecord]) -> dict[str, set[str]]:
    """Collect valid EKPO commodity codes per model from active PO items.

    EKPO ``Commodity Code`` (SAP ``STAWN``) holds the EU CN/TARIC code copied
    onto the purchase-order item. Deleted items are ignored because they are
    not current data.

    Args:
        records: All mapped source records of the import.

    Returns:
        One entry per model with at least one active EKPO item. The value is
        the set of distinct valid 8-10 digit codes on those items; an empty
        set means every active item of the model has a blank or invalid code.
    """

    codes: dict[str, set[str]] = {}
    for mapped in records:
        if mapped.logical_source != "EKPO":
            continue
        values = mapped.envelope.values
        if _is_deleted(values.get("Deletion Indicator")):
            continue
        model = _model_id(values.get("Cross-plant CM") or values.get("Material#1"))
        if not model:
            continue
        model_codes = codes.setdefault(model, set())
        commodity_code = _text(values.get("Commodity Code"))
        if commodity_code and CN_CODE.fullmatch(commodity_code):
            model_codes.add(commodity_code)
    return codes


def map_s4_direct_records(
    import_id: str,
    records: list[_MappedRecord],
    contracts: Mapping[str, FieldContract],
    recorded_at: datetime,
    findings: list[ValidationFinding],
) -> list[FieldAssertion]:
    """Map product master, purchasing, care, and recycling observations."""

    assertions: list[FieldAssertion] = []
    internal_to_standard, english_labels = _care_indexes(
        records, import_id=import_id, findings=findings
    )
    known_models = _known_model_ids(records)
    cn_codes_by_model = _active_cn_codes(records)
    models_without_cn_code = sum(
        1 for model_codes in cn_codes_by_model.values() if not model_codes
    )
    emitted_findings: set[tuple[str, str]] = set()

    for mapped in records:
        values = mapped.envelope.values
        source = mapped.logical_source
        if source == "EKPO":
            if _is_deleted(values.get("Deletion Indicator")):
                commodity_code = _text(values.get("Commodity Code"))
                subject = _model_id(
                    values.get("Cross-plant CM") or values.get("Material#1")
                )
                if commodity_code and CN_CODE.fullmatch(commodity_code):
                    assertions.extend(
                        _assertions_for_fact(
                            import_id=import_id,
                            mapped=mapped,
                            contracts=contracts,
                            recorded_at=recorded_at,
                            subject_id=subject,
                            field_id="F016",
                            base_view=ViewKind.CURRENT,
                            value=commodity_code,
                            raw_value=values.get("Commodity Code"),
                            match_method="rejected:deleted_EKPO_item",
                            confidence=1.0,
                            governance=GovernanceStatus.REJECTED,
                        )
                    )
                    # Only worth reporting when no active item of the same
                    # model supplies the code; otherwise F016 is still filled.
                    if not cn_codes_by_model.get(subject or ""):
                        _add_finding_once(
                            findings,
                            emitted_findings,
                            import_id=import_id,
                            code="CN_CODE_ONLY_ON_DELETED_ITEMS",
                            message=(
                                "Commodity-code evidence exists only on deleted "
                                "EKPO items and is retained as rejected history, "
                                "not current data."
                            ),
                            snapshot_id=mapped.snapshot.snapshot_id,
                        )
                continue
            variant_subject = _text(values.get("Material#1"))
            subject = _model_id(values.get("Cross-plant CM") or variant_subject)
            for field_id, value in (
                ("F010", subject),
                ("F095", values.get("Purchasing Document")),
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
                        value=value,
                        raw_value=value,
                    )
                )
            for field_id, value in (
                ("F007", values.get("EAN/UPC")),
                ("F009", values.get("EAN/UPC")),
                ("F071", values.get("Size")),
            ):
                assertions.extend(
                    _assertions_for_fact(
                        import_id=import_id,
                        mapped=mapped,
                        contracts=contracts,
                        recorded_at=recorded_at,
                        subject_id=variant_subject or subject,
                        field_id=field_id,
                        base_view=ViewKind.CURRENT,
                        value=value,
                        raw_value=value,
                    )
                )
            # F016 CN Code / TARIC. Active EKPO items are the only CN/TARIC
            # source in the current exports. The value is approved when every
            # active item of the model agrees on one code. Different codes
            # stay candidates: all EKPO rows share one observation time, so
            # governance selection would otherwise drop them without a reason.
            commodity_code = _text(values.get("Commodity Code"))
            model_codes = cn_codes_by_model.get(subject or "", set())
            if commodity_code is not None:
                if CN_CODE.fullmatch(commodity_code):
                    consistent = len(model_codes) == 1
                    assertions.extend(
                        _assertions_for_fact(
                            import_id=import_id,
                            mapped=mapped,
                            contracts=contracts,
                            recorded_at=recorded_at,
                            subject_id=subject,
                            field_id="F016",
                            base_view=ViewKind.CURRENT,
                            value=commodity_code,
                            raw_value=values.get("Commodity Code"),
                            match_method=(
                                "direct:EKPO.CommodityCode"
                                if consistent
                                else "candidate:EKPO.CommodityCode:conflict"
                            ),
                            confidence=1.0 if consistent else 0.5,
                            governance=(
                                GovernanceStatus.APPROVED
                                if consistent
                                else GovernanceStatus.CANDIDATE
                            ),
                        )
                    )
                    if not consistent:
                        _add_finding_once(
                            findings,
                            emitted_findings,
                            import_id=import_id,
                            code="CN_CODE_CONFLICT_ACROSS_PO_ITEMS",
                            message=(
                                "Active EKPO items of the same model carry "
                                "different Commodity Codes; F016 stays a "
                                "candidate until the codes agree."
                            ),
                            snapshot_id=mapped.snapshot.snapshot_id,
                        )
                else:
                    _add_finding_once(
                        findings,
                        emitted_findings,
                        import_id=import_id,
                        code="CN_CODE_INVALID_FORMAT",
                        message="A non-blank EKPO Commodity Code was not 8-10 digits.",
                        snapshot_id=mapped.snapshot.snapshot_id,
                    )
            if not model_codes:
                # The rule is in place; the data is not. Name the gap so the
                # blocked F016 traces back to the source, not to the mapper.
                _add_finding_once(
                    findings,
                    emitted_findings,
                    import_id=import_id,
                    code="CN_CODE_MISSING_ON_ACTIVE_ITEMS",
                    message=(
                        f"{models_without_cn_code} model(s) have active EKPO "
                        "items without a valid Commodity Code (STAWN); F016 "
                        "CN Code / TARIC stays missing for them."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                )
            continue

        if source == "MAKT":
            material = _text(values.get("Material"))
            language = _text(values.get("Language Key"))
            if material in known_models and language == "EN":
                value = values.get("Material Description")
                assertions.extend(
                    _assertions_for_fact(
                        import_id=import_id,
                        mapped=mapped,
                        contracts=contracts,
                        recorded_at=recorded_at,
                        subject_id=material,
                        field_id="F014",
                        base_view=ViewKind.CURRENT,
                        value=value,
                        raw_value=value,
                    )
                )
            continue

        if source == "MARA":
            material = _text(values.get("Material#1"))
            if material is None:
                continue
            subject = _model_id(material)
            if material in known_models:
                for field_id, value in (("F010", material),):
                    assertions.extend(
                        _assertions_for_fact(
                            import_id=import_id,
                            mapped=mapped,
                            contracts=contracts,
                            recorded_at=recorded_at,
                            subject_id=subject,
                            field_id=field_id,
                            base_view=ViewKind.CURRENT,
                            value=value,
                            raw_value=value,
                        )
                    )
                brand = _text(values.get("Brand"))
                if brand is not None:
                    identity = _brand_identity(brand)
                    assertions.extend(
                        _assertions_for_fact(
                            import_id=import_id,
                            mapped=mapped,
                            contracts=contracts,
                            recorded_at=recorded_at,
                            subject_id=subject,
                            field_id="F013",
                            base_view=ViewKind.CURRENT,
                            value=(
                                field_value(identity[0], identity[1])
                                if identity
                                else field_value(None, {"code": brand})
                            ),
                            raw_value=brand,
                            match_method="direct_brand_code",
                            governance=(
                                GovernanceStatus.APPROVED
                                if identity
                                else GovernanceStatus.CANDIDATE
                            ),
                        )
                    )
            if len(material) == 16 and subject in known_models:
                for field_id, value in (
                    ("F007", values.get("EAN/UPC")),
                    ("F009", values.get("EAN/UPC")),
                    ("F071", values.get("Main Size")),
                ):
                    assertions.extend(
                        _assertions_for_fact(
                            import_id=import_id,
                            mapped=mapped,
                            contracts=contracts,
                            recorded_at=recorded_at,
                            subject_id=material,
                            field_id=field_id,
                            base_view=ViewKind.CURRENT,
                            value=value,
                            raw_value=value,
                        )
                    )
            care_codes = _mara_care_codes(values.get("Care Code"))
            care = _decoded_care(care_codes, internal_to_standard, english_labels)
            if care and len(material) == 13:
                care_assertions = _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F072",
                    base_view=ViewKind.CURRENT,
                    value=care,
                    raw_value=values.get("Care Code"),
                    rule_version=f"{MAPPING_VERSION}:care-decode-v1",
                )
                assertions.extend(care_assertions)
                temperature = _wash_temperature(care)
                if temperature is not None:
                    inputs = {item.view: item.assertion_id for item in care_assertions}
                    assertions.extend(
                        _assertions_for_fact(
                            import_id=import_id,
                            mapped=mapped,
                            contracts=contracts,
                            recorded_at=recorded_at,
                            subject_id=subject,
                            field_id="F073",
                            base_view=ViewKind.CURRENT,
                            value=temperature,
                            raw_value=values.get("Care Code"),
                            unit="°C",
                            rule_version=f"{MAPPING_VERSION}:wash-temperature-v1",
                            match_method="derived_from_care_label",
                            inferred=True,
                            derivation_by_view=inputs,
                        )
                    )
            continue

        if source == "RECYCLED_BOM":
            subject = _model_id(values.get("Material"))
            if subject not in known_models:
                _add_finding_once(
                    findings,
                    emitted_findings,
                    import_id=import_id,
                    code="RECYCLED_RESULT_UNMATCHED_MODEL",
                    message=(
                        "Recycled-BOM results are retained as raw records because "
                        "their materials do not resolve to an imported DPP model."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                )
                continue
            percentage = _number(values.get("RECYCLED_PERCENTAGE"))
            component = _text(values.get("Kz Multipart"))
            assertions.extend(
                _assertions_for_fact(
                    import_id=import_id,
                    mapped=mapped,
                    contracts=contracts,
                    recorded_at=recorded_at,
                    subject_id=subject,
                    field_id="F026",
                    base_view=ViewKind.CURRENT,
                    value=(
                        field_value(
                            percentage,
                            {
                                "basis": "whole_garment_weight",
                                "component_position": component,
                                "percentage": percentage,
                                "header_net_weight": _number(
                                    values.get("HEADER_NET_WEIGHT")
                                ),
                                "recycled_weight": _number(
                                    values.get("RECYCLED_WEIGHT")
                                ),
                                "weight_unit": _text(values.get("Unit of Weight")),
                                "plant": _text(values.get("Plant")),
                                "multipart": component,
                                "source": "RECYCLED_BOM",
                            },
                        )
                        if percentage is not None
                        else None
                    ),
                    raw_value={
                        key: values.get(key)
                        for key in (
                            "HEADER_NET_WEIGHT",
                            "RECYCLED_WEIGHT",
                            "Unit of Weight",
                            "Plant",
                            "Kz Multipart",
                            "RECYCLED_PERCENTAGE",
                        )
                    },
                    unit="%",
                    rule_version=f"{MAPPING_VERSION}:s4-recycled-weight-v1",
                    match_method="direct_whole_garment_weight_observation",
                )
            )
            continue
    return assertions
