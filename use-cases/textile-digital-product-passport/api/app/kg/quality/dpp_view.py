"""Synthetic ``quality_report`` DPP evidence view built from lab quality reports.

Quality reports are committed independently of the S/4 / label-supplier bundle import,
and DPP versions only pin import revisions. So instead of storing quality
values as DPP assertions, this module derives them live at read time from the
reviewer-confirmed report JSON already persisted on ``DPP_KG_QUALITY_JOB``.

Flow:
    active report rows -> derive_quality_fields() per report
    -> product links (8/13/16-digit) collapsed to 13-digit models
    -> merge_reports() per model (latest report wins per field)
    -> quality_dpp() shapes the values like any other DPP view projection,
       so readiness, the authoritative merge and the export consume it as-is.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from typing import Any, Iterable, Mapping

from pydantic import ValidationError

from app.kg.quality.fields import QualityFieldValue, derive_quality_fields, merge_reports
from app.kg.quality.schema import QualityReport

logger = logging.getLogger(__name__)

# Name of the synthetic evidence view (never stored in DPP_KG_ASSERTION).
QUALITY_VIEW = "quality_report"

# Passport metadata fields shared by every view of one DPP version.
_METADATA_FIELDS = {"F001", "F002", "F003", "F004"}

ModelIndex = dict[str, dict[str, QualityFieldValue]]


def _linked_models(resolution: Mapping[str, Any] | None) -> set[str]:
    """Return the 13-digit product models a report's resolution links to.

    Variant links (16 digits) collapse to their model so the values apply at
    model level, like the other model-granularity DPP fields.

    Args:
        resolution: Persisted resolution JSON (``{"links": [...]}``).

    Returns:
        Distinct 13-digit model ids.
    """

    models: set[str] = set()
    for link in (resolution or {}).get("links", []) or []:
        subject_id = str(link.get("subject_id") or "")
        if len(subject_id) >= 13 and subject_id[:13].isdigit():
            models.add(subject_id[:13])
    return models


def build_index(rows: Iterable[Mapping[str, Any]]) -> ModelIndex:
    """Derive and merge quality field values per linked product model.

    Args:
        rows: ``list_active_quality_reports`` rows (report + resolution JSON).

    Returns:
        ``model_id -> {field_id -> QualityFieldValue}``. Reports whose stored
        JSON no longer validates are skipped and logged, never fatal.
    """

    per_model: dict[str, list[dict[str, QualityFieldValue]]] = defaultdict(list)
    for row in rows:
        try:
            report = QualityReport.model_validate(row.get("extracted_report") or {})
        except ValidationError:
            logger.warning("Skipping quality job %s: stored report is invalid", row.get("job_id"))
            continue
        values = derive_quality_fields(
            report, job_id=str(row.get("job_id")), finished_at=row.get("finished_at")
        )
        if not values:
            continue
        for model_id in _linked_models(row.get("resolution")):
            per_model[model_id].append(values)
    return {model_id: merge_reports(parts) for model_id, parts in per_model.items()}


class QualityViewIndex:
    """In-process cache of the quality-derived field values per model."""

    def __init__(self, repository: Any) -> None:
        """Keep the repository used to list active reports.

        Args:
            repository: Object exposing ``list_active_quality_reports`` and
                ``active_quality_signature`` (the HANA repository).
        """

        self.repository = repository
        self._signature: tuple[int, str] | None = None
        self._index: ModelIndex = {}
        # ponytail: every read re-checks a COUNT/MAX signature and rebuilds from
        # all active report JSON on change. Fine for hundreds of reports;
        # materialize derived values into a HANA table at commit if that grows.
        self._lock = threading.Lock()

    def index(self, as_of: Any = None) -> ModelIndex:
        """Return the full model index, rebuilding it if reports changed.

        Args:
            as_of: Optional historical cutoff. Historical reads bypass the cache.

        Returns:
            ``model_id -> {field_id -> QualityFieldValue}``.
        """

        if as_of is not None:
            return build_index(self.repository.list_active_quality_reports(as_of))
        with self._lock:
            signature = self.repository.active_quality_signature()
            if signature != self._signature:
                self._index = build_index(self.repository.list_active_quality_reports())
                self._signature = signature
            return self._index

    def values_for(self, model_id: str, as_of: Any = None) -> dict[str, QualityFieldValue]:
        """Return the quality-derived field values of one product model.

        Args:
            model_id: 13-digit model id (a 16-digit variant id is truncated).
            as_of: Optional historical cutoff.

        Returns:
            ``field_id -> QualityFieldValue`` (empty when no report is linked).
        """

        return self.index(as_of).get(str(model_id)[:13], {})


def quality_dpp(
    template_dpp: Mapping[str, Any],
    values: Mapping[str, QualityFieldValue],
) -> dict[str, Any]:
    """Shape quality values as a DPP view projection.

    Args:
        template_dpp: Any stored-view projection of the same subject (normally
            S/4 ``current``); supplies field order, names, contract metadata
            and the passport metadata fields F001-F004.
        values: Quality-derived values for the subject's model.

    Returns:
        A DPP-shaped dict with ``view = "quality_report"``. Derived fields are
        ``AVAILABLE`` with quality provenance; every other field is ``MISSING``.
    """

    fields: list[dict[str, Any]] = []
    for template in template_dpp.get("fields", []) or []:
        field_id = str(template.get("field_id"))
        if field_id in _METADATA_FIELDS:
            fields.append(dict(template))
            continue
        base = {
            key: template[key]
            for key in ("field_id", "name", "poc_disposition", "obligation", "raw_contract")
            if key in template
        }
        derived = values.get(field_id)
        if derived is None:
            base.update(
                value=None,
                unit=template.get("unit"),
                governance_status="CANDIDATE",
                value_status="MISSING",
                provenance=[],
                candidates=[],
            )
        else:
            base.update(
                value=derived.value,
                details=derived.details,
                raw_value=derived.value,
                unit=derived.unit or template.get("unit"),
                governance_status="APPROVED",
                value_status="AVAILABLE",
                observed_at=derived.report_date,
                recorded_at=derived.finished_at,
                published_at=derived.finished_at,
                provenance=derived.provenance(),
                candidates=[],
            )
        fields.append(base)
    dpp = dict(template_dpp)
    dpp["view"] = QUALITY_VIEW
    dpp["fields"] = fields
    return dpp


def demo() -> None:
    """Self-check: links collapse to models, values land in a DPP shape."""

    rows = [
        {
            "job_id": "job-1",
            "finished_at": "2026-07-15",
            "extracted_report": {
                "report_metadata": {"report_number": "00.0000001", "report_date": "2026-07-14"},
                "chemical_tests": [{"test_family": "azo_arylamines", "value": "n.d."}],
            },
            "resolution": {
                "links": [
                    {"subject_kind": "product-model", "subject_id": "1234567800001"},
                    {"subject_kind": "product-variant", "subject_id": "1234567800002003"},
                ]
            },
        },
        {"job_id": "broken", "extracted_report": {"unexpected": 1}, "resolution": {}},
    ]
    index = build_index(rows)
    assert set(index) == {"1234567800001", "1234567800002"}
    template = {
        "model_id": "1234567800001",
        "view": "current",
        "fields": [
            {"field_id": "F001", "name": "DPP UUID", "value": "u", "value_status": "AVAILABLE"},
            {"field_id": "F034", "name": "Azo Dyes", "value": None, "value_status": "MISSING"},
            {"field_id": "F065", "name": "Pilling", "value": None, "value_status": "MISSING"},
        ],
    }
    dpp = quality_dpp(template, index["1234567800001"])
    by_id = {item["field_id"]: item for item in dpp["fields"]}
    assert dpp["view"] == QUALITY_VIEW
    assert by_id["F001"]["value"] == "u"
    assert by_id["F034"]["value"] == "Compliant"
    assert by_id["F034"]["provenance"][0]["source_kind"] == "QUALITY_REPORT"
    assert by_id["F065"]["value_status"] == "MISSING"
    print("quality dpp view self-check passed")


if __name__ == "__main__":
    demo()
