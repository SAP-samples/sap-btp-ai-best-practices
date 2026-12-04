"""Per-field authoritative-source policy for the combined DPP view.

The client validation matrix (``client-validation-matrix-2026-09.xlsx``, sheet
"Validation matrix") assigns one authoritative source to each DPP field: ``SAP``
(S/4HANA), ``LABEL`` (printed care label) or ``QUALITY`` (lab quality
reports). This module holds that seed mapping plus the pure rule that turns a
source into the evidence view it is read from (``SAP`` -> ``current``,
``LABEL`` -> ``printed_label``, ``QUALITY`` -> ``quality_report``).

``current`` and ``printed_label`` are stored HANA views (``ViewKind``
members). ``quality_report`` is synthetic: its values are derived from the
ingested quality reports at read time. It is deliberately NOT a ``ViewKind``
member, because adding one would change every product's projection hash.

The mapping is persisted and editable in the ``DPP_KG_FIELD_AUTHORITY``
table; this module owns only the immutable seed and the source->view resolution
reused by the read service (to build the synthetic ``authoritative`` view) and
by the settings API.

Fallback rule (from the client email): when a field's authoritative source has
no available value, the remaining sources are tried in the fixed order SAP,
LABEL, QUALITY (see :func:`fallback_order`), so the combined DPP still carries
the best available evidence. That fallback is applied at read time in
``read_service``; this module only declares authority, its view and the order.
"""

from __future__ import annotations

from typing import Mapping

from app.kg.domain import ViewKind

# Canonical authoritative-source tokens. These mirror the source families the
# governance layer already uses (S/4 vs label supplier) and are stored verbatim in the
# authority table.
# QUALITY is the lab quality-report source; at 7 characters it fits the
# existing NVARCHAR(10) AUTHORITATIVE_SOURCE column, so no DDL change.
SAP = "SAP"
LABEL = "LABEL"
QUALITY = "QUALITY"
# Order matters: it is also the fixed fallback order after the primary source.
VALID_SOURCES: tuple[str, ...] = (SAP, LABEL, QUALITY)

# Synthetic evidence view derived from quality reports at read time.
QUALITY_VIEW = "quality_report"

# Email rule: S/4HANA is the master system for any field the client did not
# assign to the label supplier. Fields absent from SEED resolve to this source.
DEFAULT_SOURCE = SAP

# field_id -> (authoritative_source, source_comment), transcribed verbatim from
# the matrix "Authoritative source" and "Source Comments" columns. Fields the
# client left blank are intentionally absent and resolve to DEFAULT_SOURCE.
# The lab-tested fields (F031/F032/F034/F064/F065/F066, once seeded as SAP with
# the comment "Test Report") plus F067/F068/F085 default to the quality reports;
# composition (F023/F024) stays with the printed label.
SEED: dict[str, tuple[str, str | None]] = {
    "F001": (SAP, None),
    "F002": (SAP, None),
    "F003": (SAP, "Creation date of first DPP version = creation date of label-supplier file"),
    "F004": (SAP, None),
    "F006": (LABEL, None),
    "F007": (SAP, None),
    "F009": (LABEL, None),
    "F010": (SAP, None),
    "F013": (SAP, None),
    "F014": (SAP, None),
    "F015": (SAP, None),
    "F016": (SAP, None),
    "F017": (LABEL, None),
    "F018": (LABEL, None),
    "F019": (SAP, None),
    "F020": (SAP, None),
    "F021": (SAP, None),
    "F023": (LABEL, None),
    "F024": (LABEL, None),
    "F025": (LABEL, None),
    "F026": (LABEL, None),
    "F031": (QUALITY, None),
    "F032": (QUALITY, None),
    "F034": (QUALITY, None),
    "F038": (SAP, None),
    "F053": (LABEL, None),
    "F055": (LABEL, None),
    "F057": (LABEL, None),
    "F058": (LABEL, None),
    "F061": (LABEL, None),
    "F062": (LABEL, None),
    "F064": (QUALITY, None),
    "F065": (QUALITY, None),
    "F066": (QUALITY, None),
    "F067": (QUALITY, None),
    "F068": (QUALITY, None),
    "F072": (LABEL, None),
    "F073": (SAP, None),
    "F085": (QUALITY, None),
    "F086": (SAP, None),
    "F095": (LABEL, None),
}

# Seed values superseded by a later release, keyed by field id. Bootstrap
# switches a stored row to the current SEED source only while it still holds
# exactly this (source, comment) pair, so user edits are never overwritten.
# It then replaces the old comment with the current SEED comment wherever the
# stored comment still equals it (comments are seed-only, never user-edited).
SUPERSEDED_SEED: dict[str, tuple[str, str]] = {
    fid: (SAP, "Test Report")
    for fid in ("F031", "F032", "F034", "F064", "F065", "F066")
}

_SOURCE_VIEW: dict[str, str] = {
    SAP: ViewKind.CURRENT.value,
    LABEL: ViewKind.PRINTED_LABEL.value,
    QUALITY: QUALITY_VIEW,
}


def normalize_source(value: object) -> str:
    """Return a validated upper-case authoritative-source token.

    Args:
        value: Candidate source string (any case) or ``None``.

    Returns:
        ``SAP``, ``LABEL`` or ``QUALITY``.

    Raises:
        ValueError: If the value is not a known authoritative source.
    """

    text = str(value).strip().upper() if value is not None else ""
    if text not in VALID_SOURCES:
        raise ValueError(
            f"Unknown authoritative source {value!r}; expected one of {VALID_SOURCES}"
        )
    return text


def normalize_field_id(field_id: object) -> str:
    """Return an upper-case, whitespace-trimmed field identifier."""

    return str(field_id).strip().upper()


def authoritative_view(source: object) -> str:
    """Return the evidence view read for an authoritative source.

    Args:
        source: ``SAP``, ``LABEL`` or ``QUALITY`` (any case).

    Returns:
        ``"current"`` for SAP and ``"printed_label"`` for the label supplier (the values of
        the stored ``ViewKind`` members), or the synthetic ``"quality_report"``
        for QUALITY.

    Raises:
        ValueError: If the source is unknown.
    """

    return _SOURCE_VIEW[normalize_source(source)]


def fallback_order(source: object) -> list[str]:
    """Return the sources to try, in order, when resolving one field's value.

    Args:
        source: The field's authoritative source (any case).

    Returns:
        The normalized primary source first, then the remaining sources in the
        fixed order SAP, LABEL, QUALITY. Example: ``fallback_order("label")``
        returns ``["LABEL", "SAP", "QUALITY"]``.

    Raises:
        ValueError: If the source is unknown.
    """

    primary = normalize_source(source)
    return [primary, *(s for s in VALID_SOURCES if s != primary)]


def resolve_source(
    field_id: object, overrides: Mapping[str, str] | None = None
) -> str:
    """Return the authoritative source for a field, honouring live overrides.

    Args:
        field_id: DPP field identifier (e.g. ``"F023"``).
        overrides: Optional field_id -> source map (the persisted table),
            taking precedence over the immutable seed.

    Returns:
        ``SAP``, ``LABEL`` or ``QUALITY``; ``DEFAULT_SOURCE`` when neither
        the overrides nor the seed name the field.
    """

    fid = normalize_field_id(field_id)
    if overrides and fid in overrides:
        return normalize_source(overrides[fid])
    seeded = SEED.get(fid)
    return seeded[0] if seeded else DEFAULT_SOURCE


def demo() -> None:
    """Run assertion-based self-checks for the authority policy."""

    # Seed integrity: every value is a valid source; comments are str or None.
    for fid, (source, comment) in SEED.items():
        assert source in VALID_SOURCES, fid
        assert comment is None or isinstance(comment, str), fid

    # Every superseded seed row now has a different current seed value.
    for fid, old in SUPERSEDED_SEED.items():
        assert fid in SEED and SEED[fid][0] != old[0], fid

    # Source -> view mapping (stored views compare equal to ViewKind members).
    assert authoritative_view("sap") == ViewKind.CURRENT
    assert authoritative_view(LABEL) == ViewKind.PRINTED_LABEL
    assert authoritative_view("Quality") == QUALITY_VIEW

    # Fallback order: primary first, then the rest in SAP, LABEL, QUALITY.
    assert fallback_order(SAP) == [SAP, LABEL, QUALITY]
    assert fallback_order("label") == [LABEL, SAP, QUALITY]
    assert fallback_order(QUALITY) == [QUALITY, SAP, LABEL]

    # Resolution: seed, override precedence, and default fallback.
    assert resolve_source("F023") == LABEL  # care-label composition -> label supplier
    assert resolve_source("F031") == QUALITY  # test report -> quality reports
    assert resolve_source("F085") == QUALITY
    assert resolve_source("F999") == DEFAULT_SOURCE  # unlisted -> S/4 master
    assert resolve_source("F023", {"F023": "SAP"}) == SAP  # override wins

    # Validation rejects unknown sources.
    try:
        normalize_source("Zalando")
    except ValueError:
        pass
    else:  # pragma: no cover - defensive
        raise AssertionError("normalize_source accepted an unknown source")

    print(f"field_authority demo OK ({len(SEED)} seeded fields)")


if __name__ == "__main__":
    demo()
