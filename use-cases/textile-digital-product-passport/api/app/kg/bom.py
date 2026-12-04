"""Shared BOM selection and recyclability rules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime
from typing import Any

from app.kg.client_profile import load_client_profile

BOM_USAGE = "1"
BOM_ALTERNATIVE = "1"
BOM_SELECTION_DATE = date(2099, 12, 31)
RECYCLABILITY_EXCLUDED_MATERIAL_GROUPS = frozenset(
    {"4702", "4704", "4706", "4707", "4709", "5001", "5101", "5102", "5104"}
)


def _text(value: Any) -> str | None:
    """Return a trimmed source value or ``None`` for a blank cell."""

    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _date(value: Any) -> date | None:
    """Return a source date from native or ISO-serialized workbook values."""

    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = _text(value)
    if text is None:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def is_selected_mast(values: Mapping[str, Any]) -> bool:
    """Return whether a MAST row is in the confirmed generic-product scope."""

    material = _text(values.get("Material"))
    return bool(
        material
        and len(material) == 13
        # The BOM plant is client configuration (client profile), not a code constant.
        and _text(values.get("Plant")) == load_client_profile().bom_plant
        and _text(values.get("BOM Usage")) == BOM_USAGE
        and _text(values.get("Alternative BOM")) == BOM_ALTERNATIVE
    )


def is_effective_bom_record(
    values: Mapping[str, Any],
    selection_date: date = BOM_SELECTION_DATE,
) -> bool:
    """Return whether a non-deleted STKO/STPO row is effective on the date."""

    if _text(values.get("Deletion Indicator")) or _text(values.get("Deletion Flag")):
        return False
    valid_from = _date(values.get("Valid From"))
    valid_to = _date(values.get("Valid to") or values.get("Valid To"))
    return (valid_from is None or valid_from <= selection_date) and (
        valid_to is None or valid_to >= selection_date
    )


def selected_boms_by_model(
    mast_rows: Iterable[Mapping[str, Any]],
    stko_rows: Iterable[Mapping[str, Any]],
) -> dict[str, tuple[str, ...]]:
    """Return effective BOM identities per generic model under confirmed filters."""

    active_headers = {
        (_text(row.get("Bill of Material")), _text(row.get("Alternative BOM")))
        for row in stko_rows
        if is_effective_bom_record(row)
    }
    selected: dict[str, set[str]] = {}
    for row in mast_rows:
        if not is_selected_mast(row):
            continue
        model = _text(row.get("Material"))
        bom = _text(row.get("Bill of Material"))
        alternative = _text(row.get("Alternative BOM"))
        if model and bom and (bom, alternative) in active_headers:
            selected.setdefault(model, set()).add(bom)
    return {model: tuple(sorted(boms)) for model, boms in selected.items()}


def recyclability_inclusion(material_group: Any) -> bool | None:
    """Return inclusion for a known material group, or ``None`` when missing."""

    group = _text(material_group)
    if group is None:
        return None
    return group not in RECYCLABILITY_EXCLUDED_MATERIAL_GROUPS
