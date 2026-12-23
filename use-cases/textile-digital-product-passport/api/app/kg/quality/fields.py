"""Derive DPP field values from one confirmed lab quality report.

This module turns a parsed :class:`app.kg.quality.schema.QualityReport` into the
DPP fields a lab report can substantiate (fibre composition, restricted
substances, durability grades, the testing laboratory). The result feeds the
synthetic ``quality_report`` evidence view built in
:mod:`app.kg.quality.dpp_view`, which the authoritative merge, readiness,
product comparison and DPP export consume alongside the S/4 and label-supplier views.

Value rules (agreed with the business owner):

- Lab results are never reduced to one grade: every pilling / laundering /
  abrasion / strength result is kept as one structured list entry.
- Grades keep the lab notation verbatim (``"2-3"``, ``">4"``); no conversion.
- A field is only emitted when the report actually supports it. Anything the
  report did not test is simply absent, so the view reports it as MISSING.

Run the self-check:

    PYTHONPATH=api .venv/bin/python -m app.kg.quality.fields
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from app.kg.mapping.common import (
    CERTIFICATE_PERCENTAGE,
    _fibre_qualifier,
    _public_fibre_name,
)
from app.kg.quality.schema import (
    ChemicalTestFamily,
    ColourFastnessType,
    Component,
    QualityReport,
)

# Provenance tag carried by every quality-derived field value.
QUALITY_SOURCE_KIND = "QUALITY_REPORT"

# ISO 2076 / EN 17005 fibre abbreviations that labs print instead of full names
# (e.g. "51 % CLY, 49 % CO"). Mapped to the English names understood by the
# shared F023 vocabulary in ``_public_fibre_name``.
_ISO_FIBRE_CODES: dict[str, str] = {
    "CO": "cotton",
    "WO": "wool",
    "WS": "cashmere",
    "SE": "silk",
    "LI": "linen",
    "CV": "viscose",
    "CLY": "lyocell",
    "CMD": "modal",
    "MD": "modal",
    "PES": "polyester",
    "PET": "polyester",
    "PL": "polyester",
    "PA": "polyamide",
    "PP": "polypropylene",
    "PAN": "acrylic",
    "EL": "elastane",
    "EA": "elastane",
}

# Raw chemical results that mean "nothing found": not detected, or below the
# reporting limit ("< 5"). Anything else containing a digit is a detection.
_NOT_DETECTED = {"n.d.", "n.d", "nd", "not detected", "-", "--", "—"}

# Physical test types grouped per DPP field.
_STRENGTH_TESTS = {
    "tensile_max_force": "tensile (max force, grab)",
    "tear_force": "tear (Elmendorf)",
}


@dataclass(frozen=True)
class QualityFieldValue:
    """One DPP field value derived from one quality report.

    Attributes:
        field_id: DPP contract field id (e.g. ``F065``).
        value: Public value (scalar, list or structured dict).
        unit: Unit of measure, when one applies to the whole value.
        details: Supporting context (methods, verdicts, declared values).
        report_number: Lab report number the value comes from.
        job_id: Quality-report job id (stable provenance record id).
        report_date: Report issue date (ISO string) used for recency.
        finished_at: Job commit timestamp, tie-breaker for recency.
    """

    field_id: str
    value: Any
    unit: str | None
    details: dict[str, Any] = field(default_factory=dict)
    report_number: str = ""
    job_id: str = ""
    report_date: str | None = None
    finished_at: Any = None

    def recency_key(self) -> tuple[str, str]:
        """Return the sort key used to pick the latest report per field."""

        return (str(self.report_date or ""), str(self.finished_at or ""))

    def provenance(self) -> list[dict[str, Any]]:
        """Return provenance entries shaped like the DPP projection's."""

        return [
            {
                "source_snapshot_id": None,
                "source_record_id": self.job_id,
                "source_kind": QUALITY_SOURCE_KIND,
                "locator": f"quality-report:{self.report_number}",
                "observed_at": self.report_date,
                "recorded_at": self.finished_at,
            }
        ]


def _plain(value: Any) -> Any:
    """Unwrap enums to their string value; leave everything else untouched."""

    return value.value if isinstance(value, Enum) else value


def _compact(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Drop empty keys so list entries only show what the lab reported."""

    return {key: value for key, value in entry.items() if value not in (None, "", [])}


def _number(text: str) -> int | float:
    """Parse a percentage string, returning an int when it is whole."""

    number = float(text.replace(",", "."))
    return int(number) if number.is_integer() else number


def parse_composition(text: str | None) -> list[dict[str, Any]]:
    """Parse a lab fibre-composition string into structured fibre rows.

    Supports percentage-first ("59.2% Cotton, 40.8% Polyester"), ISO codes
    ("51 % CLY, 49 % CO"), qualifiers ("60% cotton (organic)") and name-first
    ("Cotton 60%") notations.

    Args:
        text: Free-text composition as printed on the report.

    Returns:
        ``[{"fibre", "percentage", "qualifier", "label"}]`` in report order.
        Returns ``[]`` when nothing parses, or when the percentages add up to
        more than 100 (several components listed together, so no single
        product-level composition can be stated).
    """

    if not text:
        return []
    matches = list(CERTIFICATE_PERCENTAGE.finditer(text))
    rows: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        label = re.split(r"[,;/\n]", text[match.end() : end])[0].strip(" .:-")
        if not label:
            # Name-first notation: take the words right before the percentage.
            start = matches[index - 1].end() if index else 0
            label = re.split(r"[,;/\n:]", text[start : match.start()])[-1].strip(" .:-")
        if not label:
            continue
        lookup = _ISO_FIBRE_CODES.get(label.upper(), label)
        rows.append(
            {
                "fibre": _public_fibre_name("", lookup),
                "percentage": _number(match.group("percentage")),
                "qualifier": _fibre_qualifier(label),
                "label": label,
            }
        )
    # ponytail: >100 % means several components were listed together; we refuse
    # to guess a product-level split. Parse per component if labs start doing this.
    if sum(row["percentage"] for row in rows) > 100.5:
        return []
    return rows


def _component_labels(components: Iterable[Component]) -> dict[str, str]:
    """Map component ids to a readable ``"<id> <description>"`` label."""

    labels: dict[str, str] = {}
    for component in components:
        if component.component_id:
            labels[component.component_id] = " ".join(
                part for part in (component.component_id, component.description) if part
            )
    return labels


def _is_detected(raw: str | None) -> bool:
    """Return whether a raw chemical result is an actual detection."""

    text = (raw or "").strip().casefold()
    if text in _NOT_DETECTED or text.startswith("<"):
        return False
    return any(char.isdigit() for char in text)


def _methods(items: Iterable[Any]) -> list[str]:
    """Return the distinct test methods of a set of observations, in order."""

    seen: list[str] = []
    for item in items:
        method = getattr(item, "method", None)
        if method and method not in seen:
            seen.append(method)
    return seen


# Azo-arylamine verdicts that settle one substance (finding #15).
_AZO_RESOLVED_VERDICTS = frozenset({"passed", "not_applicable"})


def _is_not_detected(raw: str | None) -> bool:
    """Return whether a raw chemical result explicitly reports no detection.

    Unlike ``not _is_detected(raw)``, an empty result is not "not detected".
    """

    text = (raw or "").strip().casefold()
    return bool(text) and (text in _NOT_DETECTED or text.startswith("<"))


def _azo_state(item: Any) -> str:
    """Classify one azo-arylamine result as failed, resolved or unresolved.

    Resolved: verdict passed or not applicable, or no verdict (or
    ``unknown``) with an explicit "not detected" result such as ``n.d.``.
    Unresolved: not tested, not assessed, or no verdict with a detected or
    missing result.
    """

    verdict = _plain(item.verdict)
    if verdict == "failed":
        return "failed"
    if verdict in _AZO_RESOLVED_VERDICTS:
        return "resolved"
    if verdict in (None, "unknown") and _is_not_detected(item.value):
        return "resolved"
    return "unresolved"


def azo_compliance(azo_tests: Sequence[Any]) -> str:
    """Return the F034 value for a report's azo-arylamine results.

    ``Non-compliant`` when any result failed; ``Compliant`` only when every
    result is resolved (passed, not applicable, or reported as not detected);
    otherwise ``Inconclusive``. Before, any report without a failure was
    ``Compliant``, even when results were not tested or missing (finding
    #15).

    Args:
        azo_tests: Chemical tests of the azo-arylamine family (at least one).

    Returns:
        ``Compliant``, ``Non-compliant`` or ``Inconclusive``.
    """

    states = {_azo_state(item) for item in azo_tests}
    if "failed" in states:
        return "Non-compliant"
    if states == {"resolved"}:
        return "Compliant"
    return "Inconclusive"

def derive_quality_fields(
    report: QualityReport,
    *,
    job_id: str,
    finished_at: Any = None,
) -> dict[str, QualityFieldValue]:
    """Derive every DPP field value one quality report substantiates.

    Args:
        report: Confirmed (reviewer-approved) extracted quality report.
        job_id: Quality-report job id, used as the provenance record id.
        finished_at: Job commit timestamp, used as the recency tie-breaker.

    Returns:
        ``field_id -> QualityFieldValue`` for the fields the report supports.
        Fields the report did not test are absent.
    """

    meta = report.report_metadata
    number = (meta.report_number or "").strip()
    components = _component_labels(report.components)
    values: dict[str, QualityFieldValue] = {}

    def emit(field_id: str, value: Any, unit: str | None = None, **details: Any) -> None:
        """Record one derived field value with shared report context."""

        values[field_id] = QualityFieldValue(
            field_id=field_id,
            value=value,
            unit=unit,
            details=_compact({"report_number": number, **details}),
            report_number=number,
            job_id=job_id,
            report_date=meta.report_date,
            finished_at=finished_at,
        )

    def component(component_id: str | None) -> str | None:
        """Return the readable component label for an observation."""

        return components.get(component_id or "", component_id)

    # F023 / F024: lab-determined fibre composition.
    composition = report.fibre_composition
    fibres = parse_composition(composition.determined_composition)
    if fibres:
        context = {
            "determined_composition": composition.determined_composition,
            "declared_composition": report.sample_description.declared_fibre_composition,
            "verdict": _plain(composition.verdict),
            "deviation": composition.deviation,
            "method": composition.test_method,
        }
        emit("F023", [row["fibre"] for row in fibres], **context)
        emit("F024", [row["percentage"] for row in fibres], "%", **context)

    # F031 / F032: REACH SVHC, only when the report states an EU verdict.
    overall = report.overall_assessment
    svhc_verdict = _plain(overall.eu_svhc_verdict)
    reach_verdict = _plain(overall.eu_reach_pop_verdict)
    if svhc_verdict or reach_verdict:
        detected = [
            _compact(
                {
                    "substance": item.substance,
                    "family": _plain(item.test_family),
                    "value": item.value,
                    "unit": item.unit,
                    "component": component(item.component_id),
                }
            )
            for item in report.chemical_tests
            if _is_detected(item.value)
        ]
        emit(
            "F031",
            _compact(
                {
                    "eu_svhc_verdict": svhc_verdict,
                    "eu_reach_pop_verdict": reach_verdict,
                    "detected_substances": detected or "None detected",
                }
            ),
            reach_reference=report.limit_value_catalogues.reach_reference,
        )
        if detected:
            emit("F032", detected)

    # F034: banned azo colourants (REACH Annex XVII entry 43).
    azo = [
        item
        for item in report.chemical_tests
        if item.test_family == ChemicalTestFamily.azo_arylamines
    ]
    if azo:
        emit(
            "F034",
            azo_compliance(azo),
            substances_tested=len(azo),
            substances_failed=[
                item.substance for item in azo if _azo_state(item) == "failed"
            ],
            # Results that make F034 "Inconclusive", listed for reviewers.
            substances_unresolved=[
                item.substance for item in azo if _azo_state(item) == "unresolved"
            ],
            methods=_methods(azo),
        )

    # Physical tests: keep every result as one list entry.
    def physical(test_types: set[str]) -> list[Any]:
        """Return the physical results whose test type is in ``test_types``."""

        return [t for t in report.physical_tests if _plain(t.test_type) in test_types]

    def physical_entries(results: list[Any], value_key: str) -> list[dict[str, Any]]:
        """Shape physical results as compact list entries."""

        return [
            _compact(
                {
                    "test": _STRENGTH_TESTS.get(_plain(t.test_type)),
                    "interval": t.interval,
                    value_key: t.value,
                    "unit": t.unit,
                    "verdict": _plain(t.verdict),
                    "component": component(t.component_id),
                }
            )
            for t in results
        ]

    for field_id, test_types, value_key in (
        ("F064", {"abrasion_rubs"}, "value"),
        ("F065", {"pilling"}, "grade"),
        ("F067", {"dimensional_stability"}, "value"),
        ("F068", set(_STRENGTH_TESTS), "value"),
    ):
        results = physical(test_types)
        if results:
            emit(
                field_id,
                physical_entries(results, value_key),
                "grade" if value_key == "grade" else None,
                physical_tests_verdict=_plain(overall.physical_tests_verdict),
                methods=_methods(results),
            )

    # F066: colour fastness to laundering (wash), every grade kept.
    laundering = [
        item
        for item in report.colour_fastness
        if item.test_type == ColourFastnessType.laundering
    ]
    if laundering:
        emit(
            "F066",
            [
                _compact(
                    {
                        "attribute": (item.attribute or "").replace("_", " ") or None,
                        "adjacent_fibre": item.adjacent_fibre,
                        "direction": item.direction,
                        "grade": item.grade,
                        "verdict": _plain(item.verdict),
                        "component": component(item.component_id),
                    }
                )
                for item in laundering
            ],
            "grade",
            methods=_methods(laundering),
        )

    # Evidence-only fields (default authority stays with S/4 or the label supplier).
    if meta.laboratory_name:
        emit("F085", meta.laboratory_name, location=meta.laboratory_location)
    supplier = report.product_identification.supplier_name
    if supplier:
        emit("F055", supplier)
    if number:
        emit("F086", f"Quality report {number}", laboratory=meta.laboratory_name)
    return values


def merge_reports(
    per_report: Iterable[Mapping[str, QualityFieldValue]],
) -> dict[str, QualityFieldValue]:
    """Pick, per field, the value of the most recent report that has it.

    Recency is the report date (ISO string), then the job commit timestamp.

    Args:
        per_report: One ``derive_quality_fields`` result per linked report.

    Returns:
        ``field_id -> QualityFieldValue`` with the latest value per field.
    """

    merged: dict[str, QualityFieldValue] = {}
    for values in per_report:
        for field_id, value in values.items():
            current = merged.get(field_id)
            if current is None or value.recency_key() > current.recency_key():
                merged[field_id] = value
    return merged


def demo() -> None:
    """Self-check on a fixture shaped like a real knitwear report."""

    assert parse_composition("59.2% Cotton, 40.8% Polyester") == [
        {"fibre": "Cotton", "percentage": 59.2, "qualifier": None, "label": "Cotton"},
        {"fibre": "Polyester (PET)", "percentage": 40.8, "qualifier": None, "label": "Polyester"},
    ]
    assert [r["fibre"] for r in parse_composition("51 % CLY, 49 % CO")] == ["Lyocell", "Cotton"]
    organic = parse_composition("main fabric: 60% cotton (organic), 40% polyester (recycled)")
    assert [(r["percentage"], r["qualifier"]) for r in organic] == [(60, "organic"), (40, "recycled")]
    assert [r["fibre"] for r in parse_composition("Cotton 95%, Elastane 5%")] == ["Cotton", "Elastane"]
    assert parse_composition("Shell: 100% Cotton; Lining: 100% Polyester") == []

    report = QualityReport.model_validate(
        {
            "report_metadata": {
                "report_number": "00.0000001",
                "report_date": "2026-07-14",
                "laboratory_name": "Example Lab Ltd.",
            },
            "product_identification": {"material_id": "12345678", "supplier_name": "Supplier A"},
            "components": [{"component_id": "1.1", "description": "Knitted fabric"}],
            "fibre_composition": {
                "determined_composition": "59.2% Cotton, 40.8% Polyester",
                "verdict": "passed",
            },
            "chemical_tests": [
                {"test_family": "azo_arylamines", "substance": f"Amine {i}", "value": "n.d."}
                for i in range(28)
            ],
            "colour_fastness": [
                {"test_type": "laundering", "attribute": "change_of_colour", "grade": "4-5"},
                {"test_type": "laundering", "attribute": "staining", "adjacent_fibre": "Cotton", "grade": "4-5"},
                {"test_type": "light", "grade": ">4"},
            ],
            "physical_tests": [
                {"test_type": "pilling", "interval": f"{rubs} rubs", "value": grade, "component_id": "1.1"}
                for rubs, grade in ((125, "3-4"), (500, "3"), (1000, "2-3"), (2000, "2"))
            ]
            + [
                {"test_type": "fuzzing", "interval": "500 rubs", "value": "3"},
                {
                    "test_type": "dimensional_stability",
                    "interval": "length, 3 washes",
                    "value": "-3.0",
                    "unit": "%",
                },
            ],
        }
    )
    values = derive_quality_fields(report, job_id="job-1", finished_at="2026-07-15")
    assert values["F024"].value == [59.2, 40.8]
    assert values["F023"].value == ["Cotton", "Polyester (PET)"]
    assert values["F034"].value == "Compliant"
    assert len(values["F065"].value) == 4
    assert values["F065"].value[-1] == {
        "interval": "2000 rubs",
        "grade": "2",
        "component": "1.1 Knitted fabric",
    }
    assert values["F067"].value == [
        {"interval": "length, 3 washes", "value": "-3.0", "unit": "%"}
    ]
    assert len(values["F066"].value) == 2  # light fastness is not a wash grade
    assert values["F085"].value == "Example Lab Ltd."
    assert "F031" not in values and "F032" not in values  # no EU SVHC verdict
    assert "F064" not in values and "F068" not in values  # not tested

    # Latest report wins per field; older reports still fill untested fields.
    newer = derive_quality_fields(
        report.model_copy(
            update={
                "report_metadata": report.report_metadata.model_copy(
                    update={"report_number": "00.0000002", "report_date": "2026-08-01"}
                ),
                "physical_tests": [],
            }
        ),
        job_id="job-2",
    )
    merged = merge_reports([values, newer])
    assert merged["F034"].report_number == "00.0000002"
    assert merged["F065"].report_number == "00.0000001"
    print("quality fields self-check passed")


if __name__ == "__main__":
    demo()
