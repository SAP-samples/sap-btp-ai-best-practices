"""Deterministic consistency checks of an extracted quality report.

The LLM extraction copies values and verdicts from the PDF. A verdict that
contradicts the values next to it (for example a substance marked failed
although the report says "n.d.", or an overall "passed" while one of its
tests failed) can come from an extraction error or from text in the document
that tries to steer the model (finding #9). These checks run on the stored
draft and return review warnings; the reviewer sees them before confirming.
They never change the extracted data.

Usage:
    warnings = verdict_consistency_warnings(QualityReport.model_validate(draft))
"""

from __future__ import annotations

from typing import Any

from app.kg.quality.fields import _is_not_detected as _not_detected
from app.kg.quality.schema import QualityReport


def _plain(value: Any) -> str | None:
    """Return the string value of an enum member (or the value itself)."""

    return getattr(value, "value", value)


def verdict_consistency_warnings(report: QualityReport) -> list[str]:
    """Return human-readable warnings for contradictory verdicts.

    Checks:
    * a chemical result marked ``failed`` whose value says not detected;
    * ``chemical_tests_verdict`` ``passed`` while a chemical result failed;
    * ``physical_tests_verdict`` ``passed`` while a physical test failed;
    * ``fibre_composition_verdict`` different from the composition section's
      own pass/fail verdict.

    Args:
        report: Extracted report (draft).

    Returns:
        Warnings, empty when nothing contradicts.
    """

    warnings: list[str] = []
    failed_chemicals = []
    for item in report.chemical_tests:
        if _plain(item.verdict) != "failed":
            continue
        failed_chemicals.append(item)
        if _not_detected(item.value):
            warnings.append(
                f"{item.substance or 'A chemical result'} is marked failed but its value "
                f"is {item.value!r} (not detected); check the PDF."
            )
    overall = report.overall_assessment
    if _plain(overall.chemical_tests_verdict) == "passed" and failed_chemicals:
        warnings.append(
            f"The overall chemical verdict is passed, but {len(failed_chemicals)} "
            "chemical result(s) are marked failed; check the PDF."
        )
    failed_physical = [t for t in report.physical_tests if _plain(t.verdict) == "failed"]
    if _plain(overall.physical_tests_verdict) == "passed" and failed_physical:
        warnings.append(
            f"The overall physical verdict is passed, but {len(failed_physical)} "
            "physical test(s) are marked failed; check the PDF."
        )
    section = _plain(report.fibre_composition.verdict)
    summary = _plain(overall.fibre_composition_verdict)
    if section in {"passed", "failed"} and summary in {"passed", "failed"} and section != summary:
        warnings.append(
            f"The fibre composition is {section} in its section but {summary} in the "
            "overall assessment; check the PDF."
        )
    return warnings
