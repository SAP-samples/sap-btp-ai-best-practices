"""Build versioned RDF data and provenance graph projections."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Mapping, Sequence

from rdflib import Graph

from app.kg.bom import (
    BOM_SELECTION_DATE,
    is_effective_bom_record,
    recyclability_inclusion,
    selected_boms_by_model,
)
from app.kg.domain import FieldAssertion, ImportPayload, ViewKind
from app.kg.field_values import evidence_value, split_field_value
from app.kg.governance import (
    RevisionKey,
    belongs_to_model,
    digest,
    model_ids,
)
from app.kg.rdf import build_instance_graph


def graph_iris(
    base_iri: str,
    import_id: str,
    contract_hash: str,
) -> tuple[str, str, str]:
    """Return immutable ontology, data, and provenance graph IRIs."""

    return (
        f"{base_iri}/ontology/{contract_hash}",
        f"{base_iri}/import/{import_id}/data",
        f"{base_iri}/import/{import_id}/provenance",
    )


def rdf_literal(value: Any) -> Any:
    """Return a scalar RDF value, serializing structured facts as JSON."""

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    return value


def build_rdf_graphs(
    payload: ImportPayload,
    selected: Mapping[RevisionKey, Sequence[FieldAssertion]],
    attachments: Sequence[tuple[str, Sequence[str]]],
) -> tuple[Graph, Graph]:
    """Build separate active data and provenance graphs."""

    return (
        build_instance_graph(rdf_data_payload(payload, selected)),
        build_instance_graph(rdf_provenance_payload(payload, selected, attachments)),
    )


def rdf_data_payload(
    payload: ImportPayload,
    selected: Mapping[RevisionKey, Sequence[FieldAssertion]],
) -> dict[str, list[dict[str, Any]]]:
    """Map selected facts and their source rows into linked data entities.

    Args:
        payload: Normalized import payload containing assertions and source rows.
        selected: Canonical assertions keyed by subject, field, and evidence view.

    Returns:
        Collections consumed by ``build_instance_graph`` for the data graph.
    """

    models = model_ids(payload.assertions)
    model_set = set(models)
    selected_assertions = [
        assertion
        for key, assertions in selected.items()
        if key[2] == ViewKind.CURRENT.value
        for assertion in assertions
    ]
    by_subject_field: dict[tuple[str, str], list[Any]] = defaultdict(list)
    details_by_subject_field: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for assertion in selected_assertions:
        public_value, details = split_field_value(
            assertion.field_id, assertion.normalized_value
        )
        key = (assertion.subject_id, assertion.field_id)
        if public_value is not None and public_value not in by_subject_field[key]:
            by_subject_field[key].append(public_value)
        evidence = details if details is not None else public_value
        if evidence is not None and evidence not in details_by_subject_field[key]:
            details_by_subject_field[key].append(evidence)

    snapshot_kind = {
        snapshot.snapshot_id: snapshot.source_kind for snapshot in payload.snapshots
    }
    records = {record.record_id: record for record in payload.records}
    fibre_descriptions: dict[str, str] = {}
    for record in payload.records:
        source_kind = snapshot_kind.get(record.snapshot_id)
        values = record.normalized_payload
        code = values.get("Textile Fiber Code")
        description = values.get("Txtl. Fbr Code Desc.")
        if code is None or description is None:
            continue
        if source_kind == "WRF_FIBER_CODES":
            fibre_descriptions.setdefault(str(code), str(description))
        elif source_kind == "WRF_FIBER_CODEST" and values.get("Language Key") == "EN":
            fibre_descriptions[str(code)] = str(description)

    footprints: dict[tuple[str, str, str], dict[str, Any]] = {}
    for assertion in payload.assertions:
        value = evidence_value(assertion.field_id, assertion.normalized_value)
        if (
            assertion.field_id != "F038"
            or assertion.view is not ViewKind.CURRENT
            or not isinstance(value, Mapping)
        ):
            continue
        order_id = value.get("purchase_order")
        variant_id = value.get("variant_material")
        item_number = value.get("item_number")
        if order_id is None or variant_id is None or item_number is None:
            continue
        footprints[(str(order_id), str(variant_id), str(item_number))] = {
            "co2_material_tonnes": value.get("co2_material_ton"),
            "co2_product_tonnes": value.get("co2_product_ton"),
            "co2_transport_upstream_tonnes": value.get(
                "co2_transport_upstream_ton"
            ),
            "co2_transport_downstream_tonnes": value.get(
                "co2_transport_downstream_ton"
            ),
            "co2_total_tonnes": value.get("co2_ton"),
            "kg_co2e_per_garment": value.get("kg_co2e_per_garment"),
            "transport_mode": value.get("transport_mode"),
            "order_quantity": value.get("order_quantity"),
            "order_unit": value.get("order_unit"),
            "pcf_methodology": value.get("methodology"),
            "pcf_reference_year": value.get("reference_year"),
            "co2_governance_status": assertion.governance.value,
            "co2_source_snapshot_id": assertion.source_snapshot_id,
            "purchase_order_date": value.get("purchase_order_date"),
        }
    order_created_at: dict[str, Any] = {}
    for record in payload.records:
        if snapshot_kind.get(record.snapshot_id) != "EKKO":
            continue
        order_number = record.normalized_payload.get("Purchasing Document")
        if order_number is not None:
            order_created_at[str(order_number)] = record.normalized_payload.get(
                "Created On"
            ) or record.normalized_payload.get("Document Date")
    for (order_id, _, _), footprint in footprints.items():
        if footprint.get("purchase_order_date") is not None:
            order_created_at[order_id] = footprint["purchase_order_date"]

    organizations: dict[str, dict[str, Any]] = {}
    facilities: dict[str, dict[str, Any]] = {}
    certifications: dict[str, dict[str, Any]] = {}
    product_models: list[dict[str, Any]] = []
    purchase_orders: dict[str, dict[str, Any]] = {}
    for model_id in models:
        def values(field_id: str) -> list[Any]:
            """Return selected values for the model currently being projected."""

            return by_subject_field.get((model_id, field_id), [])

        def details(field_id: str) -> list[Any]:
            """Return structured evidence for the current model and field."""

            return details_by_subject_field.get((model_id, field_id), [])

        supplier_value = values("F055")
        supplier_id = None
        facility_id = None
        if supplier_value:
            supplier_label = str(rdf_literal(supplier_value[0]))
            supplier_id = digest(["organization", supplier_label])[:24]
            facility_id = digest(["facility", supplier_label])[:24]
            organizations[supplier_id] = {
                "id": supplier_id,
                "label": supplier_label,
            }
            facilities[facility_id] = {
                "id": facility_id,
                "label": supplier_label,
                "organization_id": supplier_id,
                "country": values("F057")[0] if values("F057") else None,
            }
        certification_ids = []
        for assertion in payload.assertions:
            if (
                assertion.subject_id != model_id
                or assertion.field_id != "F061"
                or assertion.view is not ViewKind.CURRENT
                or assertion.governance.value == "REJECTED"
            ):
                continue
            value = evidence_value(assertion.field_id, assertion.normalized_value)
            if not isinstance(value, Mapping) or not any(
                value.get(key) is not None for key in ("sequence", "name", "text")
            ):
                continue
            scheme = value.get("scheme") if isinstance(value, dict) else value
            sequence = value.get("sequence") if isinstance(value, dict) else None
            certification_id = digest(
                ["certification", model_id, scheme, sequence]
            )[:24]
            certification_ids.append(certification_id)
            certifications[certification_id] = {
                "id": certification_id,
                "certification_type": scheme,
                "certificate_sequence": sequence,
                "certificate_name": value.get("name") if isinstance(value, dict) else None,
                "certificate_text": value.get("text") if isinstance(value, dict) else None,
                "valid_from": (
                    assertion.effective_from.date()
                    if assertion.effective_from is not None
                    else None
                ),
                "valid_until": (
                    assertion.effective_to.date()
                    if assertion.effective_to is not None
                    else None
                ),
            }
        for order_number in values("F095"):
            order_id = str(order_number)
            purchase_orders[order_id] = {
                "id": order_id,
                "created_at": order_created_at.get(order_id),
            }
        product_models.append(
            {
                "id": model_id,
                "label": values("F014")[0] if values("F014") else model_id,
                "brand": rdf_literal(values("F013")[0]) if values("F013") else None,
                "category": rdf_literal(values("F015")[0]) if values("F015") else None,
                "material_group": (
                    details("F015")[0].get("material_group")
                    if details("F015") and isinstance(details("F015")[0], Mapping)
                    else None
                ),
                "expected_business_part_count": (
                    details("F015")[0].get("expected_part_count")
                    if details("F015") and isinstance(details("F015")[0], Mapping)
                    else None
                ),
                "country_of_origin": (
                    rdf_literal(values("F053")[0]) if values("F053") else None
                ),
                "supplier_id": supplier_id,
                "facility_id": facility_id,
                "certification_ids": certification_ids,
            }
        )

    variants: dict[str, dict[str, Any]] = {}
    for subject_id in sorted({item.subject_id for item in selected_assertions}):
        model_id = next(
            (
                model
                for model in models
                if belongs_to_model(subject_id, model) and subject_id != model
            ),
            None,
        )
        if model_id:
            sizes = by_subject_field.get((subject_id, "F071"), [])
            variants[subject_id] = {
                "id": subject_id,
                "product_model_id": model_id,
                "size": sizes[0] if sizes else None,
            }

    purchase_order_items: dict[str, dict[str, Any]] = {}
    for assertion in payload.assertions:
        if (
            assertion.field_id != "F095"
            or assertion.view is not ViewKind.CURRENT
            or assertion.source_record_id is None
            or snapshot_kind.get(assertion.source_snapshot_id or "") != "EKPO"
        ):
            continue
        record = records.get(assertion.source_record_id)
        if record is None or record.status != "VALID":
            continue
        order_id = str(assertion.normalized_value).strip()
        item_number = str(record.normalized_payload.get("Item#1", "")).strip()
        variant_id = str(record.normalized_payload.get("Material#1", "")).strip()
        model_id = assertion.subject_id
        if (
            not order_id
            or not item_number
            or not variant_id
            or model_id not in model_set
            or not belongs_to_model(variant_id, model_id)
        ):
            continue
        variants.setdefault(
            variant_id,
            {
                "id": variant_id,
                "product_model_id": model_id,
                "size": record.normalized_payload.get("Size"),
            },
        )
        purchase_orders.setdefault(
            order_id,
            {"id": order_id, "created_at": order_created_at.get(order_id)},
        )
        purchase_order_items[f"{order_id}-{item_number}"] = {
            "id": f"{order_id}-{item_number}",
            "purchase_order_id": order_id,
            "product_variant_id": variant_id,
            "item_number": item_number,
            "stock_segment": record.normalized_payload.get("Stock Segment"),
            **footprints.get((order_id, variant_id, item_number), {}),
        }

    components: dict[str, dict[str, Any]] = {}
    fibres: dict[str, dict[str, Any]] = {}
    percentages: dict[tuple[str, str, str, str], Any] = {}
    for model_id in models:
        category_values = details_by_subject_field.get((model_id, "F015"), [])
        if category_values and isinstance(category_values[0], Mapping):
            for part in category_values[0].get("parts", []):
                position = str(part.get("position", ""))
                component_id = f"{model_id}:business:{position}"
                components[component_id] = {
                    "id": component_id,
                    "label": part.get("description"),
                    "product_model_id": model_id,
                    "part_code": position,
                    "component_description": part.get("description"),
                    "source": "ZDPP_MATKL_MP",
                }
        for value in details_by_subject_field.get((model_id, "F024"), []):
            if not isinstance(value, dict):
                continue
            key = (
                model_id,
                str(value.get("component_code")),
                str(value.get("component_position")),
                str(value.get("fibre_position")),
            )
            percentages[key] = value.get("percentage")
        for value in details_by_subject_field.get((model_id, "F023"), []):
            if not isinstance(value, dict):
                continue
            component_code = str(value.get("component_code"))
            component_position = str(value.get("component_position"))
            fibre_position = str(value.get("fibre_position"))
            component_id = f"{model_id}:{component_code}:{component_position}"
            fibre_id = f"{component_id}:{fibre_position}"
            components[component_id] = {
                "id": component_id,
                "product_model_id": model_id,
                "part_code": component_code,
            }
            fibres[fibre_id] = {
                "id": fibre_id,
                "label": fibre_descriptions.get(str(value.get("fibre_code"))),
                "component_part_id": component_id,
                "fibre_type": value.get("fibre_code"),
                "percentage": percentages.get(
                    (model_id, component_code, component_position, fibre_position)
                ),
            }

    bom_candidates = selected_boms_by_model(
        (
            record.normalized_payload
            for record in payload.records
            if snapshot_kind.get(record.snapshot_id) == "MAST"
        ),
        (
            record.normalized_payload
            for record in payload.records
            if snapshot_kind.get(record.snapshot_id) == "STKO"
        ),
    )
    bom_by_model = {
        model: set(boms)
        for model, boms in bom_candidates.items()
        if model in model_set and len(boms) == 1
    }
    product_model_by_id = {item["id"]: item for item in product_models}
    for model_id, boms in bom_by_model.items():
        product_model_by_id[model_id]["bill_of_material"] = next(iter(boms))
        product_model_by_id[model_id]["bom_selection_date"] = BOM_SELECTION_DATE

    material_group_by_component: dict[str, str] = {}
    english_description_by_component: dict[str, str] = {}
    for record in payload.records:
        source_kind = snapshot_kind.get(record.snapshot_id)
        values = record.normalized_payload
        if source_kind == "MARA":
            material = values.get("Material#1")
            group = values.get("Material Group")
            if material is not None and group is not None:
                material_group_by_component[str(material)] = str(group)
        elif source_kind == "MAKT" and values.get("Language Key") == "EN":
            material = values.get("Material")
            description = values.get("Material Description")
            if material is not None and description is not None:
                english_description_by_component[str(material)] = str(description)
    for record in payload.records:
        if snapshot_kind.get(record.snapshot_id) != "STPO":
            continue
        values = record.normalized_payload
        if not is_effective_bom_record(values):
            continue
        bom = str(values.get("Bill of Material", ""))
        component_material = values.get("Component")
        item_number = values.get("Item Number")
        if component_material is None or item_number is None:
            continue
        for model_id, model_boms in bom_by_model.items():
            if bom not in model_boms:
                continue
            component_id = f"{model_id}:bom:{component_material}:{item_number}"
            component_material = str(component_material)
            material_group = material_group_by_component.get(component_material)
            components[component_id] = {
                "id": component_id,
                "label": english_description_by_component.get(component_material),
                "product_model_id": model_id,
                "part_code": component_material,
                "item_number": item_number,
                "material": component_material,
                "component_description": english_description_by_component.get(
                    component_material
                ),
                "component_material_group": material_group,
                "component_included_in_recyclability": recyclability_inclusion(
                    material_group
                ),
                "quantity": values.get("Component Quantity"),
                "unit": values.get("Component UoM"),
                "textile_declaration_flag": values.get(
                    "Declaration Textile Composition"
                ),
                "source": "STPO",
                "source_snapshot_id": record.snapshot_id,
            }

    recycled_observations: dict[str, dict[str, Any]] = {}
    for assertion in payload.assertions:
        value = evidence_value(assertion.field_id, assertion.normalized_value)
        if (
            assertion.field_id != "F026"
            or assertion.view is ViewKind.DIFFERENCES
            or not isinstance(value, Mapping)
        ):
            continue
        observation_id = digest(
            [
                "recycled-content",
                assertion.subject_id,
                value.get("basis"),
                value.get("component_position"),
                value.get("percentage"),
                value.get("source"),
            ]
        )[:24]
        recycled_observations.setdefault(
            observation_id,
            {
                "id": observation_id,
                "product_model_id": assertion.subject_id,
                "basis": value.get("basis"),
                "percentage": value.get("percentage"),
                "component_position": value.get("component_position"),
                "header_net_weight": value.get("header_net_weight"),
                "recycled_weight": value.get("recycled_weight"),
                "weight_unit": value.get("weight_unit"),
                "plant": value.get("plant"),
                "multipart": value.get("multipart"),
                "source": value.get("source"),
                "source_snapshot_id": assertion.source_snapshot_id,
            },
        )

    return {
        "product_models": product_models,
        "product_variants": list(variants.values()),
        "purchase_orders": list(purchase_orders.values()),
        "purchase_order_items": list(purchase_order_items.values()),
        "component_parts": list(components.values()),
        "fibre_constituents": list(fibres.values()),
        "recycled_content_observations": list(recycled_observations.values()),
        "organizations": list(organizations.values()),
        "facilities": list(facilities.values()),
        "certifications": list(certifications.values()),
    }


def rdf_provenance_payload(
    payload: ImportPayload,
    selected: Mapping[RevisionKey, Sequence[FieldAssertion]],
    attachments: Sequence[tuple[str, Sequence[str]]],
) -> dict[str, list[dict[str, Any]]]:
    """Map assertions, revisions, and receipt events into provenance RDF."""

    models = model_ids(payload.assertions)
    assertion_by_id = {item.assertion_id: item for item in payload.assertions}
    selected_ids = {
        item.assertion_id for assertions in selected.values() for item in assertions
    }
    revision_records = [
        {
            "id": revision.revision_id,
            "assertion_id": assertion_id,
            "value": rdf_literal(assertion_by_id[assertion_id].normalized_value),
            "source_snapshot_id": assertion_by_id[assertion_id].source_snapshot_id,
            "revised_at": revision.created_at,
        }
        for revision in payload.revisions
        for assertion_id in revision.assertion_ids
    ]
    revision_records.extend(
        {
            "id": revision_id,
            "assertion_id": assertion_id,
            "value": rdf_literal(assertion_by_id[assertion_id].normalized_value),
            "source_snapshot_id": assertion_by_id[assertion_id].source_snapshot_id,
            "revised_at": assertion_by_id[assertion_id].recorded_at,
        }
        for revision_id, assertion_ids in attachments
        for assertion_id in assertion_ids
    )
    return {
        "source_snapshots": [
            {
                "id": item.snapshot_id,
                "source_system": item.source_kind,
                "source_uri": item.locator,
                "content_hash": item.content_hash,
                "captured_at": item.observed_at,
            }
            for item in payload.snapshots
        ],
        "field_assertions": [
            {
                "id": item.assertion_id,
                "subject_type": (
                    "ProductVariant"
                    if any(
                        item.subject_id != model
                        and belongs_to_model(item.subject_id, model)
                        for model in models
                    )
                    else "ProductModel"
                ),
                "subject_id": item.subject_id,
                "field_id": item.field_id,
                "value": rdf_literal(item.normalized_value),
                "source_snapshot_id": item.source_snapshot_id,
                "observed_at": item.observed_at,
                "recorded_at": item.recorded_at,
                "asserted_at": item.recorded_at,
                "effective_at": item.effective_from,
                "view": item.view.value,
                "governance_status": item.governance.value,
                "selected": item.assertion_id in selected_ids,
            }
            for item in payload.assertions
        ],
        "field_revisions": revision_records,
    }
