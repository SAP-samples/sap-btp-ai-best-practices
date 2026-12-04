"""Editable per-field criticality policy.

Criticality decides whether a DPP field blocks readiness, and at which grain:

- ``MODEL``    — blocks the 13-digit model DPP (and therefore every variant).
- ``VARIANT``  — blocks only a selected 16-digit size variant, never the model
                 view. Used for fields that are legitimately size-specific
                 (e.g. F009 GTIN/EAN, F071 Size Designation).
- ``NONE``     — not critical; still visible as a non-blocking gap.

The active policy is persisted and edited in the ``DPP_KG_CRITICALITY_SETTINGS``
table. This module owns only the level vocabulary and the seed derived from the
YAML default (`readiness_config.yaml`), so the table can be created and filled
at bootstrap with no manual migration. The read service turns the stored rows
into a :class:`app.kg.readiness.ReadinessConfig` at request time.

The same table also stores ``EMPTY_NOT_APPLICABLE``: whether an empty value for
the field means "nothing to record" (reported as ``NOT_APPLICABLE``) rather than
a gap. Its seed comes from the YAML ``not_applicable_when_empty`` list.
"""

from __future__ import annotations

from app.kg.readiness import load_config as _load_readiness_config

# Criticality levels stored in DPP_KG_CRITICALITY_SETTINGS.CRITICALITY.
NONE = "NONE"
MODEL = "MODEL"
VARIANT = "VARIANT"
VALID_LEVELS: tuple[str, ...] = (NONE, MODEL, VARIANT)


def normalize_level(value: object) -> str:
    """Return a validated upper-case criticality level.

    Args:
        value: Candidate level string (any case) or ``None``.

    Returns:
        ``NONE``, ``MODEL``, or ``VARIANT``.

    Raises:
        ValueError: If the value is not a known level.
    """

    text = str(value).strip().upper() if value is not None else ""
    if text not in VALID_LEVELS:
        raise ValueError(
            f"Unknown criticality level {value!r}; expected one of {VALID_LEVELS}"
        )
    return text


def normalize_field_id(field_id: object) -> str:
    """Return an upper-case, whitespace-trimmed field identifier."""

    return str(field_id).strip().upper()


def default_seed() -> dict[str, str]:
    """Return the field->level seed derived from the YAML default policy.

    Model-critical fields map to ``MODEL`` and variant-critical fields to
    ``VARIANT``. Fields absent from both lists are omitted (they resolve to
    ``NONE`` at read time), so the seed only carries the critical fields.

    Returns:
        ``{field_id: level}`` for every field the YAML marks critical.
    """

    config = _load_readiness_config()
    seed: dict[str, str] = {}
    for field_id in config.model_field_ids:
        seed[normalize_field_id(field_id)] = MODEL
    for field_id in config.variant_field_ids:
        # model/variant lists are validated non-overlapping in load_config.
        seed[normalize_field_id(field_id)] = VARIANT
    return seed


def default_not_applicable_seed() -> frozenset[str]:
    """Return the fields whose empty value is "not applicable" by default.

    Returns:
        Upper-case field ids from the YAML ``not_applicable_when_empty`` list.
    """

    return _load_readiness_config().not_applicable_field_ids


def split_levels(rows: dict[str, str]) -> tuple[frozenset[str], frozenset[str]]:
    """Split a field->level map into the model and variant critical sets.

    Args:
        rows: ``{field_id: level}`` from the persisted table.

    Returns:
        ``(model_field_ids, variant_field_ids)`` as upper-case frozensets;
        ``NONE`` (and any unrecognised) levels are excluded from both.
    """

    model: set[str] = set()
    variant: set[str] = set()
    for field_id, level in rows.items():
        normalized = normalize_field_id(field_id)
        text = str(level).strip().upper()
        if text == MODEL:
            model.add(normalized)
        elif text == VARIANT:
            variant.add(normalized)
    return frozenset(model), frozenset(variant)


def demo() -> None:
    """Run assertion-based self-checks for the criticality policy."""

    for good in ("none", "Model", " VARIANT "):
        assert normalize_level(good) in VALID_LEVELS, good
    for bad in ("", None, "critical", "size"):
        try:
            normalize_level(bad)
        except ValueError:
            pass
        else:  # pragma: no cover - defensive
            raise AssertionError(f"normalize_level accepted {bad!r}")

    seed = default_seed()
    assert seed, "seed must not be empty when the YAML has critical fields"
    assert all(level in (MODEL, VARIANT) for level in seed.values())
    # F009/F071 are the variant-only fields in the shipped YAML default.
    assert seed.get("F009") == VARIANT
    assert seed.get("F071") == VARIANT
    assert seed.get("F010") == MODEL

    assert "F005" in default_not_applicable_seed()

    model, variant = split_levels({"F010": "MODEL", "F009": "VARIANT", "F005": "NONE"})
    assert model == frozenset({"F010"})
    assert variant == frozenset({"F009"})

    print(f"field_criticality demo OK ({len(seed)} seeded fields)")


if __name__ == "__main__":
    demo()
