"""Separate public DPP values from structured evidence details.

Mapping rules often need row identity, source codes, and business grain that do
not belong in the contract-facing field value.  This module provides one small
envelope for keeping both shapes together inside immutable assertions and one
projection helper used by API reads and RDF generation.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

PUBLIC_VALUE_KEY = "public_value"
DETAILS_KEY = "details"


def field_value(public_value: Any, details: Any) -> dict[str, Any]:
    """Return an internal assertion envelope.

    Args:
        public_value: Contract-facing scalar or declared composite value.
        details: Structured evidence needed for provenance, ordering, or RDF.

    Returns:
        JSON-compatible envelope retained in ``NORMALIZED_VALUE_JSON``.
    """

    return {PUBLIC_VALUE_KEY: public_value, DETAILS_KEY: details}


def split_field_value(field_id: str, value: Any) -> tuple[Any, Any]:
    """Return the public value and structured details for one assertion value.

    New mapping versions use the explicit envelope.  The field-specific legacy
    branches keep historical DPP versions readable without exposing dictionaries
    as primitive contract values.

    Args:
        field_id: DPP contract identifier.
        value: Stored normalized assertion value.

    Returns:
        ``(public_value, details)``.  ``public_value`` is ``None`` when the old
        evidence cannot safely satisfy the field contract.
    """

    if isinstance(value, Mapping) and PUBLIC_VALUE_KEY in value:
        return value.get(PUBLIC_VALUE_KEY), value.get(DETAILS_KEY)
    if not isinstance(value, (Mapping, list, tuple)):
        return value, None
    if field_id == "F072" and isinstance(value, (list, tuple)):
        return list(value), None
    if not isinstance(value, Mapping):
        return None, value

    # Safe read compatibility for pre-envelope immutable assertions.
    selectors = {
        "F015": _legacy_category,
        "F024": lambda item: item.get("percentage"),
        "F026": lambda item: (
            item.get("percentage")
            if item.get("basis") == "whole_garment_weight"
            else None
        ),
        "F038": lambda item: item.get("kg_co2e_per_garment"),
        "F039": lambda item: item.get("methodology"),
        "F040": lambda item: item.get("reference_year"),
        "F062": lambda item: item.get("reference_uri"),
        "F088": lambda item: item.get("label") or item.get("scheme"),
    }
    selector = selectors.get(field_id)
    return (selector(value) if selector else None), value


def project_assertion_values(
    field_id: str,
    assertions: Sequence[Mapping[str, Any]],
    cardinality: str | None,
) -> tuple[Any, Any, bool]:
    """Project ordered assertion envelopes into one public field response.

    Args:
        field_id: DPP contract identifier.
        assertions: Selected assertion dictionaries from HANA.
        cardinality: Workbook cardinality, used to detect single-value conflicts.

    Returns:
        ``(value, details, conflict)`` with repeating rows sorted by their
        component or transaction context.
    """

    rows: list[tuple[Any, Any]] = []
    seen: set[str] = set()
    for assertion in assertions:
        public_value, details = split_field_value(
            field_id, assertion.get("normalized_value")
        )
        fingerprint = json.dumps(
            [public_value, details],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        rows.append((public_value, details))
    rows.sort(key=lambda row: _details_sort_key(row[1]))

    public_rows = [(value, details) for value, details in rows if value is not None]
    all_details = [details for _, details in rows if details not in (None, {}, [])]
    if not public_rows:
        return None, _collapse(all_details), False

    is_repeating = "n" in str(cardinality or "").casefold()
    if is_repeating or (field_id == "F038" and _has_transport_split_pcf(rows)):
        values = [value for value, _ in public_rows]
        details = [details for _, details in public_rows if details is not None]
        return _collapse(values), _collapse(details), False

    unique_values: list[Any] = []
    for value, _ in public_rows:
        if value not in unique_values:
            unique_values.append(value)
    return (
        _collapse(unique_values),
        _collapse(all_details),
        len(unique_values) > 1,
    )


def _has_transport_split_pcf(rows: Sequence[tuple[Any, Any]]) -> bool:
    """Return whether PCF rows differ by public value and transport mode.

    Args:
        rows: Deduplicated ``(public_value, details)`` records for F038.

    Returns:
        ``True`` when at least two values are attributable to different known
        transport modes. The public response must then retain each complete
        PO-grained record rather than mark the scalar field as a conflict.
    """

    public_values = {
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        for value, _ in rows
        if value is not None
    }
    transport_modes = {
        str(details["transport_mode"]).casefold()
        for _, details in rows
        if isinstance(details, Mapping) and details.get("transport_mode")
    }
    return len(public_values) > 1 and len(transport_modes) > 1


def evidence_value(field_id: str, value: Any) -> Any:
    """Return structured details when available, otherwise the public value.

    Args:
        field_id: DPP contract identifier.
        value: Stored normalized assertion value.

    Returns:
        Shape consumed by RDF/domain projection code.
    """

    public_value, details = split_field_value(field_id, value)
    return details if details is not None else public_value


def latest_provenance_assertions(
    assertions: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Return the newest assertion per selected value and source system.

    Immutable field revisions retain every equivalent receipt for history. Public
    DPP reads need one current provenance row per value/source pair so repeated
    imports do not flood agent and UI source panels.

    Args:
        assertions: Approved assertion dictionaries from one selected revision.

    Returns:
        Latest assertions in stable first-key order. Full field history remains
        unchanged in HANA and in the dedicated history endpoint.
    """

    latest: dict[tuple[str, str], Mapping[str, Any]] = {}
    for assertion in assertions:
        source = assertion.get("source") or {}
        value_key = str(assertion.get("value_hash") or _fingerprint(
            assertion.get("normalized_value")
        ))
        key = (value_key, str(source.get("source_kind") or ""))
        previous = latest.get(key)
        if previous is None or _recency_key(assertion) > _recency_key(previous):
            latest[key] = assertion
    return list(latest.values())


def validate_contract_shape(field_type: str | None, value: Any) -> None:
    """Reject structured public values for non-composite contract fields.

    Args:
        field_type: Workbook field type.
        value: Scalar, composite, or explicit internal envelope.

    Raises:
        ValueError: If a non-composite field would publish a dictionary/list.
    """

    public_value = (
        value.get(PUBLIC_VALUE_KEY)
        if isinstance(value, Mapping) and PUBLIC_VALUE_KEY in value
        else value
    )
    composite = "composite" in str(field_type or "").casefold()
    if not composite and isinstance(public_value, (Mapping, list, tuple)):
        raise ValueError(
            f"Non-composite field cannot publish {type(public_value).__name__}"
        )


def _legacy_category(value: Mapping[str, Any]) -> str | None:
    """Return one unambiguous legacy ZDPP category label."""

    labels = {
        str(part.get("description")).strip()
        for part in value.get("parts", [])
        if isinstance(part, Mapping) and part.get("description")
    }
    return next(iter(labels)) if len(labels) == 1 else None


def _collapse(values: list[Any]) -> Any:
    """Return ``None``, one value, or the original list by cardinality."""

    if not values:
        return None
    return values[0] if len(values) == 1 else values


def _details_sort_key(details: Any) -> tuple[Any, ...]:
    """Return a stable business-grain ordering for repeating field rows."""

    if not isinstance(details, Mapping):
        return ((1, str(details)),)

    def sortable(value: Any) -> tuple[int, Any]:
        """Sort numeric identifiers numerically and other values textually."""

        text = "" if value is None else str(value)
        return (0, int(text)) if text.isdigit() else (1, text)

    return tuple(
        sortable(details.get(key))
        for key in (
            "component_position",
            "fibre_position",
            "purchase_order",
            "item_number",
            "variant_material",
        )
    )


def _fingerprint(value: Any) -> str:
    """Return one deterministic JSON fingerprint for a normalized value."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _recency_key(assertion: Mapping[str, Any]) -> tuple[str, str, str]:
    """Return a comparable receipt ordering without timezone assumptions."""

    return (
        str(assertion.get("recorded_at") or ""),
        str(assertion.get("observed_at") or ""),
        str(assertion.get("assertion_id") or ""),
    )
