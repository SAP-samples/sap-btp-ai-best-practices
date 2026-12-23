"""Compute editable critical-field readiness without percentage scoring.

The YAML policy names model-critical fields and the extra fields required when
a size variant is selected. All 96 contract fields remain in the result so
non-critical gaps stay visible. The pure :func:`compute` function is reused by
product detail and the bounded portfolio snapshot.

Fields listed in ``not_applicable_field_ids`` are legitimately empty for most
products (e.g. F005 Linked Predecessor DPP UUID on a first-version passport).
When such a field has no value, :func:`compute` reports it as
``NOT_APPLICABLE`` instead of ``MISSING``; it is treated as satisfied, so it
never blocks readiness and never counts as a gap.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import yaml

_READY_STATUS = "AVAILABLE"
_MISSING_STATUS = "MISSING"
# Status reported for an empty field whose emptiness is expected, not a gap.
NOT_APPLICABLE_STATUS = "NOT_APPLICABLE"
_UNKNOWN_SECTION = "Unclassified"
_CONFIG_PATH = Path(__file__).with_name("readiness_config.yaml")


@dataclass(frozen=True, slots=True)
class ReadinessConfig:
    """Validated critical-field policy and product-label field identifiers.

    Attributes:
        version: Config schema version returned by readiness APIs.
        model_field_ids: Fields that block model-level readiness.
        variant_field_ids: Additional fields that block variant readiness.
        supplier_field_id: Field used for the portfolio supplier label.
        category_field_id: Field used for the portfolio category label.
        name_field_id: Field used for the product name.
        brand_field_id: Field used for the product brand and division details.
        section_overrides: Optional field-to-section presentation overrides.
        not_applicable_field_ids: Fields whose empty value means "nothing to
            record" rather than a data gap; reported as ``NOT_APPLICABLE``.
    """

    version: int
    model_field_ids: frozenset[str]
    variant_field_ids: frozenset[str]
    supplier_field_id: str | None
    category_field_id: str | None
    name_field_id: str | None
    brand_field_id: str | None
    section_overrides: Mapping[str, str]
    not_applicable_field_ids: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ReadinessResult:
    """Checklist readiness and complete field visibility for one projection.

    Attributes:
        is_ready: Whether every critical field is AVAILABLE.
        critical_present: Critical fields with an approved public value.
        critical_total: Critical fields expected at the selected grain.
        critical_gaps: Critical fields not AVAILABLE.
        non_critical_gaps: Visible non-critical fields not AVAILABLE.
        by_status: Status histogram across every contract field.
        sections: Per-section counts plus every field in contract order.
    """

    is_ready: bool
    critical_present: int
    critical_total: int
    critical_gaps: int
    non_critical_gaps: int
    by_status: dict[str, int]
    sections: list[dict[str, Any]]


@lru_cache(maxsize=1)
def load_config() -> ReadinessConfig:
    """Load and cache the critical-field policy from YAML.

    Returns:
        Parsed critical-field and product-label configuration.

    Raises:
        ValueError: If the two critical-field lists overlap or are malformed.
    """

    raw = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    critical = raw.get("critical", {}) or {}
    model_ids = _field_ids(critical.get("model_field_ids", []))
    variant_ids = _field_ids(critical.get("variant_field_ids", []))
    overlap = model_ids & variant_ids
    if overlap:
        raise ValueError(
            "readiness_config.yaml: model and variant critical fields overlap: "
            + ", ".join(sorted(overlap))
        )
    semantics = raw.get("semantics", {}) or {}
    return ReadinessConfig(
        version=int(raw.get("version", 1)),
        model_field_ids=model_ids,
        variant_field_ids=variant_ids,
        supplier_field_id=_optional_field_id(semantics.get("supplier_field_id")),
        category_field_id=_optional_field_id(semantics.get("category_field_id")),
        name_field_id=_optional_field_id(semantics.get("name_field_id")),
        brand_field_id=_optional_field_id(semantics.get("brand_field_id")),
        section_overrides={
            str(key).strip().upper(): str(value)
            for key, value in (raw.get("section_overrides", {}) or {}).items()
        },
        not_applicable_field_ids=_field_ids(
            (raw.get("not_applicable_when_empty", {}) or {}).get("field_ids", [])
        ),
    )


def _field_ids(values: Any) -> frozenset[str]:
    """Normalize and validate a YAML field-id sequence.

    Args:
        values: YAML sequence containing F-prefixed three-digit identifiers.

    Returns:
        Upper-case field identifiers.

    Raises:
        ValueError: If a value is not an F-prefixed three-digit identifier.
    """

    normalized = frozenset(str(value).strip().upper() for value in values or [])
    invalid = sorted(
        value
        for value in normalized
        if len(value) != 4 or not value.startswith("F") or not value[1:].isdigit()
    )
    if invalid:
        raise ValueError(
            "readiness_config.yaml: invalid critical field ids: "
            + ", ".join(invalid)
        )
    return normalized


def _optional_field_id(value: Any) -> str | None:
    """Normalize an optional field-id config value to upper-case or ``None``."""

    text = str(value).strip().upper() if value not in (None, "") else ""
    return text or None


def critical_field_ids(
    config: ReadinessConfig, *, variant_selected: bool
) -> frozenset[str]:
    """Return critical fields for model or variant readiness.

    Args:
        config: Active readiness configuration.
        variant_selected: Whether the projection targets a 16-digit variant.

    Returns:
        Model fields plus variant-only fields when a variant is selected.
    """

    return (
        config.model_field_ids | config.variant_field_ids
        if variant_selected
        else config.model_field_ids
    )


def section_of(contract: Mapping[str, Any], config: ReadinessConfig) -> str:
    """Return the configured or contract-provided section label.

    Args:
        contract: One DPP field with optional raw contract metadata.
        config: Active readiness configuration.

    Returns:
        Section label, falling back to ``Unclassified``.
    """

    field_id = str(contract.get("field_id", "")).strip().upper()
    if field_id in config.section_overrides:
        return config.section_overrides[field_id]
    raw = contract.get("raw_contract") or {}
    section = raw.get("Section") if isinstance(raw, Mapping) else None
    text = str(section).strip() if section not in (None, "") else ""
    return text or _UNKNOWN_SECTION


def compute(
    dpp_result: Mapping[str, Any],
    config: ReadinessConfig | None = None,
) -> ReadinessResult:
    """Compute checklist readiness while retaining every contract field.

    Args:
        dpp_result: A DPP projection containing field values and statuses.
        config: Optional preloaded policy; defaults to :func:`load_config`.

    Returns:
        Checklist totals and complete section-grouped field evidence.
    """

    policy = config or load_config()
    critical_ids = critical_field_ids(
        policy, variant_selected=bool(dpp_result.get("variant_id"))
    )
    status_counts: Counter[str] = Counter()
    section_fields: dict[str, list[dict[str, Any]]] = defaultdict(list)
    section_critical_present: Counter[str] = Counter()
    section_critical_total: Counter[str] = Counter()
    section_non_critical_gaps: Counter[str] = Counter()
    critical_present = 0
    non_critical_gaps = 0

    for contract in dpp_result.get("fields", []) or []:
        field_id = str(contract.get("field_id", "")).strip().upper()
        status = str(contract.get("value_status", "MISSING")).strip().upper()
        # An empty field flagged "not applicable when empty" is not a gap.
        # Only MISSING is relabelled: candidate/rejected values stay visible.
        if status == _MISSING_STATUS and field_id in policy.not_applicable_field_ids:
            status = NOT_APPLICABLE_STATUS
        section = section_of(contract, policy)
        is_satisfied = status in (_READY_STATUS, NOT_APPLICABLE_STATUS)
        is_critical = field_id in critical_ids
        blocking = is_critical and not is_satisfied
        status_counts[status] += 1

        if is_critical:
            section_critical_total[section] += 1
            if is_satisfied:
                critical_present += 1
                section_critical_present[section] += 1
        elif not is_satisfied:
            non_critical_gaps += 1
            section_non_critical_gaps[section] += 1

        section_fields[section].append(
            {
                "field_id": contract.get("field_id"),
                "name": contract.get("name"),
                "value": contract.get("value"),
                "candidate_value": contract.get("candidate_value"),
                "details": contract.get("details"),
                "unit": contract.get("unit"),
                "value_status": status,
                "governance_status": contract.get("governance_status"),
                "critical": is_critical,
                "blocking": blocking,
            }
        )

    sections = []
    for section in sorted(section_fields):
        present = section_critical_present[section]
        total = section_critical_total[section]
        sections.append(
            {
                "section": section,
                "critical_present": present,
                "critical_total": total,
                "critical_gaps": total - present,
                "non_critical_gaps": section_non_critical_gaps[section],
                "fields": section_fields[section],
            }
        )

    # Only critical ids the contract defines count (finding #29): an id that
    # is not a contract field can never be filled, so it must not turn every
    # product into "not ready". Settings edits are validated against the
    # contract as well (read_service.validated_field_edits).
    contract_ids = {
        str(contract.get("field_id", "")).strip().upper()
        for contract in dpp_result.get("fields", []) or []
    }
    critical_total = len(critical_ids & contract_ids)
    critical_gaps = critical_total - critical_present
    return ReadinessResult(
        is_ready=critical_total > 0 and critical_gaps == 0,
        critical_present=critical_present,
        critical_total=critical_total,
        critical_gaps=critical_gaps,
        non_critical_gaps=non_critical_gaps,
        by_status=dict(status_counts),
        sections=sections,
    )


def find_field_value(
    dpp_result: Mapping[str, Any], field_id: str | None
) -> Any:
    """Return one governed selected field value, or ``None``.

    Args:
        dpp_result: A DPP projection.
        field_id: Case-insensitive field identifier.

    Returns:
        Selected public value. Candidate values are deliberately excluded.
    """

    if not field_id:
        return None
    target = field_id.strip().upper()
    for contract in dpp_result.get("fields", []) or []:
        if str(contract.get("field_id", "")).strip().upper() == target:
            return contract.get("value")
    return None


def demo() -> None:
    """Run a small assertion-based checklist self-check."""

    config = ReadinessConfig(
        version=2,
        model_field_ids=frozenset({"F010", "F015"}),
        variant_field_ids=frozenset({"F071"}),
        supplier_field_id="F055",
        category_field_id="F015",
        name_field_id="F014",
        brand_field_id="F013",
        section_overrides={},
    )
    projection = {
        "variant_id": None,
        "fields": [
            _field("F010", "AVAILABLE", "1. Identity"),
            _field("F015", "MISSING", "1. Identity"),
            _field("F055", "CANDIDATE", "4. Supply"),
        ],
    }
    result = compute(projection, config)
    assert not result.is_ready
    assert result.critical_present == 1
    assert result.critical_total == 2
    assert result.critical_gaps == 1
    assert result.non_critical_gaps == 1
    assert len(result.sections) == 2

    # A flagged empty field becomes NOT_APPLICABLE and stops being a gap.
    na_config = replace(config, not_applicable_field_ids=frozenset({"F005"}))
    na_projection = {
        "variant_id": None,
        "fields": [*projection["fields"], _field("F005", "MISSING", "1. Identity")],
    }
    na_result = compute(na_projection, na_config)
    assert na_result.non_critical_gaps == 1
    assert na_result.by_status.get(NOT_APPLICABLE_STATUS) == 1
    print("readiness demo OK", result)


def _field(field_id: str, status: str, section: str) -> dict[str, Any]:
    """Build one synthetic field for :func:`demo`."""

    return {
        "field_id": field_id,
        "name": f"Field {field_id}",
        "value": f"value-{field_id}" if status == _READY_STATUS else None,
        "value_status": status,
        "governance_status": "APPROVED" if status == _READY_STATUS else "CANDIDATE",
        "raw_contract": {"Section": section},
    }


if __name__ == "__main__":
    demo()
