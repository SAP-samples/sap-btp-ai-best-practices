"""Project a parsed ``QualityReport`` into the quality RDF-builder payload.

Turns the extraction Pydantic model (:class:`app.kg.quality.schema.QualityReport`)
plus a :class:`app.kg.quality.identity.ResolvedProducts` into the collection-of-
records dict consumed by :func:`app.kg.quality.rdf.build_quality_instance_graph`.

Node identities use the same ``digest(...)[:24]`` scheme as the DPP projection
(:func:`app.kg.governance.digest`), so re-projecting the same report yields the
same IRIs and re-ingestion is idempotent (``INSERT DATA`` set-union, no dupes).

Values are copied verbatim as strings; ``Verdict`` and test-type enums are
serialized to their ``.value``. Empty result lists are tolerated.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from app.kg.governance import digest
from app.kg.quality.identity import ResolvedProducts
from app.kg.quality.schema import (
    ChemicalObservation,
    ColourFastnessResult,
    Component,
    PhysicalTestResult,
    QualityReport,
)


def _value(value: Any) -> Any:
    """Return a JSON/RDF-friendly scalar, unwrapping enums to their value."""

    if isinstance(value, Enum):
        return value.value
    return value


def _norm_method(method: Any) -> str | None:
    """Return a whitespace/case-normalized method key for dedup, or None."""

    if method is None:
        return None
    text = " ".join(str(method).split())
    return text.lower() or None


def _report_id(report: QualityReport, job_id: str) -> str:
    """Return a stable report node id (report number, else a job-scoped digest)."""

    number = report.report_metadata.report_number
    if number and str(number).strip():
        return str(number).strip()
    return digest(["quality-report", job_id])[:24]


def build_quality_payload(
    report: QualityReport,
    resolved: ResolvedProducts,
    job_id: str,
    *,
    source_snapshot_id: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build the quality RDF payload for one extracted report.

    Args:
        report: Parsed quality report.
        resolved: Product-subject resolution for the report's material id.
        job_id: Quality-report job identifier (used for id fallbacks).
        source_snapshot_id: Optional PDF provenance snapshot id to link from the
            report (``dpp:reportSource``).

    Returns:
        Mapping of quality collection name to record dicts, ready for
        :func:`app.kg.quality.rdf.build_quality_instance_graph`.
    """

    report_id = _report_id(report, job_id)
    material_id = report.product_identification.material_id

    methods: dict[str, dict[str, Any]] = {}

    def method_id_for(method: Any) -> str | None:
        """Register a method node (dedup by normalized text) and return its id."""

        key = _norm_method(method)
        if key is None:
            return None
        method_id = digest(["method", key])[:24]
        methods.setdefault(
            method_id, {"id": method_id, "method_text": str(method).strip()}
        )
        return method_id

    laboratory = _laboratory_record(report)
    sample = _sample_record(report, resolved, report_id, material_id)
    components, component_ids_by_code = _component_records(report, sample["id"])
    quality_report = _quality_report_record(
        report,
        report_id,
        sample_id=sample["id"],
        laboratory_id=laboratory["id"] if laboratory else None,
        source_snapshot_id=source_snapshot_id,
    )

    observations = _observation_records(
        report,
        report_id,
        component_ids_by_code,
        method_id_for,
    )

    payload: dict[str, list[dict[str, Any]]] = {
        "quality_reports": [quality_report],
        "samples": [sample],
        "sample_components": components,
        "quality_observations": observations,
        "methods_or_standards": list(methods.values()),
    }
    if laboratory:
        payload["organizations_lab"] = [laboratory]
    return payload


def _laboratory_record(report: QualityReport) -> dict[str, Any] | None:
    """Build the laboratory Organization record (QR7 name, QR8 location)."""

    name = report.report_metadata.laboratory_name
    location = report.report_metadata.laboratory_location
    if not name and not location:
        return None
    lab_id = digest(["lab", name, location])[:24]
    record: dict[str, Any] = {"id": lab_id}
    if name:
        record["label"] = name
    if location:
        record["location"] = location
    return record


def _sample_record(
    report: QualityReport,
    resolved: ResolvedProducts,
    report_id: str,
    material_id: str | None,
) -> dict[str, Any]:
    """Build the Sample record (QR14-27 + fibre composition QR34-38)."""

    product = report.product_identification
    sample_desc = report.sample_description
    fibre = report.fibre_composition
    sample_id = digest(["sample", report_id, material_id or ""])[:24]
    return {
        "id": sample_id,
        "material_id": product.material_id,
        "purchase_order_id": product.purchase_order_id,
        "article_number": product.article_number,
        "colour_id": product.colour_id,
        "brand": product.brand,
        "season": product.season,
        "product_group": product.product_group,
        "supplier_name": product.supplier_name,
        "supplier_address": product.supplier_address,
        "country_of_destination": product.country_of_destination,
        "sample_description": sample_desc.sample_description,
        "type_of_test": sample_desc.type_of_test,
        "declared_fibre_composition": sample_desc.declared_fibre_composition,
        "care_symbols": sample_desc.care_symbols,
        "care_instructions": sample_desc.care_instructions,
        "determined_composition": fibre.determined_composition,
        "fibre_test_method": fibre.test_method,
        "fibre_composition_verdict": _value(fibre.verdict),
        "fibre_deviation": fibre.deviation,
        "regulatory_tolerance": fibre.regulatory_tolerance,
        "product_links": [
            {"kind": link.subject_kind, "id": link.subject_id}
            for link in resolved.links
        ],
    }


def _component_records(
    report: QualityReport,
    sample_id: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build SampleComponent records (QR28-33) and a component-code index.

    Returns:
        ``(records, component_ids_by_code)`` where the index maps a printed
        component code (e.g. ``"1.1"``) to its node id so observations can join.
    """

    records: list[dict[str, Any]] = []
    ids_by_code: dict[str, str] = {}
    for component in report.components:
        code = component.component_id
        if not code:
            continue
        component_id = digest(["sample-component", sample_id, code])[:24]
        ids_by_code[str(code)] = component_id
        records.append(_component_record(component, component_id, sample_id))
    return records, ids_by_code


def _component_record(
    component: Component,
    component_id: str,
    sample_id: str,
) -> dict[str, Any]:
    """Build one SampleComponent record."""

    return {
        "id": component_id,
        "sample_id": sample_id,
        "component_code": component.component_id,
        "component_description": component.description,
        "processing_area": component.processing_area,
        "finishing": component.finishing,
        "component_colour": component.colour,
        "component_material_composition": component.material_composition,
    }


def _quality_report_record(
    report: QualityReport,
    report_id: str,
    *,
    sample_id: str,
    laboratory_id: str | None,
    source_snapshot_id: str | None,
) -> dict[str, Any]:
    """Build the QualityReport record (QR1-13, QR90-101, QR102-106)."""

    meta = report.report_metadata
    assessment = report.overall_assessment
    catalogues = report.limit_value_catalogues
    return {
        "id": report_id,
        "report_number": meta.report_number,
        "report_date": meta.report_date,
        "order_date": meta.order_date,
        "testing_start_date": meta.testing_start_date,
        "testing_end_date": meta.testing_end_date,
        "material_receipt_date": meta.material_receipt_date,
        "aim_of_test": meta.aim_of_test,
        "client_contact_person": meta.client_contact_person,
        "lab_contact_person": meta.laboratory_contact_person,
        "approvers": list(meta.approvers),
        "total_assessment": _value(assessment.total_assessment),
        "physical_tests_verdict": _value(assessment.physical_tests_verdict),
        "fibre_composition_verdict": _value(assessment.fibre_composition_verdict),
        "chemical_tests_verdict": _value(assessment.chemical_tests_verdict),
        "gots_verdict": _value(assessment.gots_verdict),
        "eu_reach_pop_verdict": _value(assessment.eu_reach_pop_verdict),
        "eu_svhc_verdict": _value(assessment.eu_svhc_verdict),
        "switzerland_verdict": _value(assessment.switzerland_verdict),
        "middle_east_verdict": _value(assessment.middle_east_verdict),
        "north_america_verdict": _value(assessment.north_america_verdict),
        "tests_not_performed": list(assessment.tests_not_performed),
        "reason_for_non_performance": assessment.reason_for_non_performance,
        "client_quality_standard_version": catalogues.client_quality_standard_version,
        "client_rsl_version": catalogues.client_rsl_version,
        "gots_version": catalogues.gots_version,
        "reach_reference": catalogues.reach_reference,
        "applicable_product_type": catalogues.applicable_product_type,
        "sample_id": sample_id,
        "laboratory_id": laboratory_id,
        "source_snapshot_id": source_snapshot_id,
    }


def _observation_records(
    report: QualityReport,
    report_id: str,
    component_ids_by_code: dict[str, str],
    method_id_for: Any,
) -> list[dict[str, Any]]:
    """Build one QualityObservation record per result row across all families."""

    records: list[dict[str, Any]] = []
    for ordinal, chem in enumerate(report.chemical_tests):
        records.append(
            _chemical_record(
                chem, ordinal, report_id, component_ids_by_code, method_id_for
            )
        )
    for ordinal, fastness in enumerate(report.colour_fastness):
        records.append(
            _fastness_record(
                fastness, ordinal, report_id, component_ids_by_code, method_id_for
            )
        )
    for ordinal, physical in enumerate(report.physical_tests):
        records.append(
            _physical_record(
                physical, ordinal, report_id, component_ids_by_code, method_id_for
            )
        )
    return records


def _observation_id(report_id: str, discriminators: list[Any]) -> str:
    """Return a stable observation node id from all discriminating fields."""

    return digest(["quality-observation", report_id, *discriminators])[:24]


def _resolve_component(
    component_ref: Any,
    component_ids_by_code: dict[str, str],
) -> str | None:
    """Best-effort map a printed component ref to a SampleComponent node id.

    Composite-sample refs (e.g. ``"1.2 C1"``) that do not match a declared
    component code simply return ``None``; the raw ref stays on the observation.
    """

    if component_ref is None:
        return None
    return component_ids_by_code.get(str(component_ref))


def _chemical_record(
    obs: ChemicalObservation,
    ordinal: int,
    report_id: str,
    component_ids_by_code: dict[str, str],
    method_id_for: Any,
) -> dict[str, Any]:
    """Build a chemical QualityObservation (QR39-55)."""

    family = _value(obs.test_family)
    observation_id = _observation_id(
        report_id,
        [
            "chemical",
            ordinal,
            family,
            obs.substance,
            obs.component_id,
            obs.value,
            obs.reporting_limit,
            obs.unit,
        ],
    )
    return {
        "id": observation_id,
        "observation_kind": "chemical",
        "test_family": family,
        "substance": obs.substance,
        "component_ref": obs.component_id,
        "sample_component_id": _resolve_component(obs.component_id, component_ids_by_code),
        "raw_value": obs.value,
        "reporting_limit": obs.reporting_limit,
        "unit": obs.unit,
        "verdict": _value(obs.verdict),
        "quality_report_id": report_id,
        "method_id": method_id_for(obs.method),
    }


def _fastness_record(
    obs: ColourFastnessResult,
    ordinal: int,
    report_id: str,
    component_ids_by_code: dict[str, str],
    method_id_for: Any,
) -> dict[str, Any]:
    """Build a colour-fastness QualityObservation (QR56-75 minus yellow)."""

    test_type = _value(obs.test_type)
    observation_id = _observation_id(
        report_id,
        [
            "colour_fastness",
            ordinal,
            test_type,
            obs.component_id,
            obs.attribute,
            obs.direction,
            obs.adjacent_fibre,
            obs.grade,
        ],
    )
    return {
        "id": observation_id,
        "observation_kind": "colour_fastness",
        "test_type": test_type,
        "component_ref": obs.component_id,
        "sample_component_id": _resolve_component(obs.component_id, component_ids_by_code),
        "attribute": obs.attribute,
        "direction": obs.direction,
        "adjacent_fibre": obs.adjacent_fibre,
        "raw_value": obs.grade,
        "verdict": _value(obs.verdict),
        "quality_report_id": report_id,
        "method_id": method_id_for(obs.method),
    }


def _physical_record(
    obs: PhysicalTestResult,
    ordinal: int,
    report_id: str,
    component_ids_by_code: dict[str, str],
    method_id_for: Any,
) -> dict[str, Any]:
    """Build a physical-performance QualityObservation (QR76-89 minus yellow)."""

    test_type = _value(obs.test_type)
    observation_id = _observation_id(
        report_id,
        [
            "physical",
            ordinal,
            test_type,
            obs.component_id,
            obs.interval,
            obs.value,
            obs.unit,
        ],
    )
    return {
        "id": observation_id,
        "observation_kind": "physical",
        "test_type": test_type,
        "component_ref": obs.component_id,
        "sample_component_id": _resolve_component(obs.component_id, component_ids_by_code),
        "interval": obs.interval,
        "raw_value": obs.value,
        "unit": obs.unit,
        "verdict": _value(obs.verdict),
        "quality_report_id": report_id,
        "method_id": method_id_for(obs.method),
    }
