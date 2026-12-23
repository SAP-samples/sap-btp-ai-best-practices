"""Shared normalization and assertion-building primitives for DPP mapping."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Mapping, Sequence
from uuid import NAMESPACE_URL, uuid5

from app.kg.adapters import RecordEnvelope, SourceDescriptor
from app.kg.client_profile import load_client_profile
from app.kg.domain import (
    FieldAssertion,
    FieldContract,
    FindingSeverity,
    GovernanceStatus,
    SourceRecord,
    SourceSnapshot,
    ValidationFinding,
    ViewKind,
)
from app.kg.field_values import validate_contract_shape

logger = logging.getLogger(__name__)

MAPPING_VERSION = "dpp-mapping-v17"
CARE_COLUMNS = (
    ("1", "WASH", "wash"),
    ("2", "BLEACH", "bleach"),
    ("3", "IRON", "iron"),
    ("4", "DRY CLEAN", "dry_clean"),
    ("5", "DRY", "dry"),
    ("6", "WET CLEAN", "wet_clean"),
)
FIBRE_COLUMN = re.compile(r"^Part(?P<part>\d{2})Comp(?P<fibre>\d+)$")
TEMPERATURE = re.compile(r"(?<!\d)(?P<temperature>[1-9]\d)(?:\s*°?\s*C)?(?!\d)")
CERTIFICATE_PERCENTAGE = re.compile(
    r"(?<![\d.,])(?P<percentage>(?:100(?:[.,]0+)?|\d{1,2}(?:[.,]\d+)?))\s*%"
)
ORGANIC_QUALIFIER = re.compile(r"\borganic(?:ally)?\b", re.IGNORECASE)
RECYCLED_QUALIFIER = re.compile(r"\brecycled\b", re.IGNORECASE)
CN_CODE = re.compile(r"^\d{8,10}$")


@dataclass(frozen=True)
class _MappedRecord:
    """Associate one envelope with its durable snapshot and source record."""

    envelope: RecordEnvelope
    logical_source: str
    snapshot: SourceSnapshot
    record: SourceRecord


def _canonical(value: Any) -> Any:
    """Return a deterministic, JSON-compatible representation of a value."""

    if isinstance(value, datetime):
        return value.isoformat(timespec="microseconds")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, Mapping):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def _digest(value: Any) -> str:
    """Return a stable SHA-256 hash for a JSON-compatible value."""

    encoded = json.dumps(
        _canonical(value),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _stable_id(*parts: Any) -> str:
    """Return a deterministic UUID for the supplied identity parts."""

    return str(uuid5(NAMESPACE_URL, _digest(parts)))


def _clean(value: Any) -> Any | None:
    """Trim strings and treat only blank source cells as unavailable."""

    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value if value else None
    return value


def _text(value: Any) -> str | None:
    """Return a lossless identifier/text representation without blank coercion."""

    value = _clean(value)
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _brand_identity(value: Any) -> tuple[str, dict[str, Any]] | None:
    """Resolve one reviewed brand or division code.

    Args:
        value: Raw source code from a material or label-supplier row.

    Returns:
        Public brand plus code/division evidence, or ``None`` for unknown codes.
    """

    code = _text(value)
    if code and code.isdigit() and len(code) < 2:
        code = code.zfill(2)
    # Client brand codes live in the client profile, not in code.
    identity = load_client_profile().brand_identities.get(code or "")
    if identity is None:
        return None
    brand, division = identity
    return brand, {"code": code, "division": division}


def _number(value: Any) -> int | float | None:
    """Parse a source number while preserving blank as unavailable."""

    value = _clean(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, Decimal)):
        decimal = Decimal(str(value))
    else:
        candidate = str(value).replace(",", ".")
        try:
            decimal = Decimal(candidate)
        except InvalidOperation:
            return None
    if decimal == decimal.to_integral_value():
        return int(decimal)
    return float(decimal)


def _decimal(value: Any) -> Decimal | None:
    """Parse one source number as an exact decimal for reconciliation checks."""

    value = _clean(value)
    if value is None:
        return None
    try:
        return Decimal(str(value).replace(",", "."))
    except InvalidOperation:
        return None


def _is_deleted(value: Any) -> bool:
    """Treat every non-blank SAP deletion indicator as deleted."""

    return _text(value) is not None


def _as_utc(value: datetime | None) -> datetime | None:
    """Return a timezone-aware UTC datetime when a timestamp is available."""

    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _relative_locator(descriptor: SourceDescriptor) -> str:
    """Return a server-root-relative locator without exposing an arbitrary path."""

    path = descriptor.source_path
    if path.parent.name.startswith("3.1."):
        return f"{path.parent.name}/{path.name}"
    return path.name


def _logical_source(envelope: RecordEnvelope) -> str:
    """Resolve a transport-independent logical source/table name."""

    configured = envelope.source.metadata.get("logical_source")
    if configured:
        return str(configured).upper()
    if envelope.source.source_type.startswith("dpp_data_model"):
        return "DPP_DATA_MODEL"
    if envelope.source.source_type.startswith("label_supplier"):
        return "LABEL_SUPPLIER"

    name = envelope.source.source_path.name.upper()
    prefixes = (
        ("EXPORT_ZDPP_LABEL_CMAT", "ZDPP_LABEL_CMAT"),
        ("EXPORT_ZC_DPP_QM_CO2_SCOPE3_CUBE", "CO2_SCOPE3"),
        ("EXPORT_ZC_DPP_QM_RECYCLED_BOM", "RECYCLED_BOM"),
        ("EXPORT_ZC_DPP_QM_RECYCLED_SUM", "RECYCLED_BOM"),
        ("EXPORT_CLN_MM_CERT_MAT", "CLN_MM_CERT_MAT"),
        ("EXPORT_WRF_CCODES_REG_T", "WRF_CCODES_REG_T"),
        ("EXPORT_WRF_CARE_CODES", "WRF_CARE_CODES"),
        ("EXPORT_WRF_FIBER_CODEST", "WRF_FIBER_CODEST"),
        ("EXPORT_WRF_FIBER_CODES", "WRF_FIBER_CODES"),
        ("EXPORT_WRF_TEXTILE_FIBR", "WRF_TEXTILE_FIBR"),
        ("EXPORT_ZDPP_MATKL_MP", "ZDPP_MATKL_MP"),
        ("EXPORT_EKKO", "EKKO"),
        ("EXPORT_EKPO", "EKPO"),
        ("EXPORT_EKPA", "EKPA"),
        ("EXPORT_EINA", "EINA"),
        ("EXPORT_LFA1", "LFA1"),
        ("EXPORT_MAKT", "MAKT"),
        ("EXPORT_MARA", "MARA"),
        ("EXPORT_MAST", "MAST"),
        ("EXPORT_STKO", "STKO"),
        ("EXPORT_STPO", "STPO"),
    )
    for prefix, logical_source in prefixes:
        if name.startswith(prefix):
            return logical_source
    return envelope.source.source_type.upper()


def _source_precedence(logical_source: str) -> int:
    """Return stable precedence metadata used by later canonical selection."""

    if logical_source == "LABEL_SUPPLIER":
        return 200
    if logical_source == "DPP_DATA_MODEL":
        return 0
    return 100


def _normalize_payload(values: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a row while retaining zero and omitting only unavailable cells."""

    return {
        str(key): _canonical(cleaned)
        for key, value in values.items()
        if (cleaned := _clean(value)) is not None
    }


def _contract_from_record(
    envelope: RecordEnvelope, contract_hash: str
) -> FieldContract:
    """Create one immutable field-contract definition from a workbook row."""

    values = envelope.values
    field_id = _text(values.get("Field ID"))
    if field_id is None:
        raise ValueError("Contract row is missing Field ID")
    name = _text(values.get("Field Name"))
    if name is None:
        raise ValueError(f"Contract field {field_id} is missing Field Name")
    return FieldContract(
        field_id=field_id,
        contract_hash=contract_hash,
        name=name,
        definition=_text(values.get("Definition")),
        field_type=_text(values.get("Field Type")),
        cardinality=_text(values.get("Cardinality")),
        granularity=_text(values.get("Granularity Level")),
        unit=_unit(values.get("Unit of Measure")),
        obligation=_text(values.get("Obligation")),
        poc_disposition=_text(values.get("Mandatory for PoC")) or "UNSPECIFIED",
        access_rights=_text(values.get("Access Rights")),
        source_system=_text(values.get("Source System")),
        source_field=_text(values.get("Table / Field")),
        calculation=_text(values.get("Calculation")),
        raw_contract=_normalize_payload(values),
    )


def _unit(value: Any) -> str | None:
    """Normalize workbook placeholders into an absent unit."""

    unit = _text(value)
    return None if unit in {None, "-", "—"} else unit


def _model_id(value: Any) -> str | None:
    """Resolve the product model of a source material identifier.

    A 16-character variant resolves to its 13-character model; a 13-character
    model and shorter identifiers (for example 10-digit component materials)
    stay as they are. Product ids are digits, occasionally with a letter (the
    sample bundle has one such model), so letters and digits are accepted.
    Any other identifier of 13 or more characters (14, 15, 17+ characters or
    other symbols) is not a product and returns ``None``: truncating it to 13
    characters would merge distinct products into one model (finding #46).

    Args:
        value: Source cell value.

    Returns:
        Model identifier, the short identifier itself, or ``None``.
    """

    identifier = _text(value)
    if identifier is None:
        return None
    if len(identifier) < 13 or (len(identifier) == 13 and identifier.isalnum()):
        return identifier
    if len(identifier) == 16 and identifier.isalnum():
        return identifier[:13]
    _warn_unsupported_identifier(identifier)
    return None


_UNSUPPORTED_IDENTIFIER_LENGTHS: set[int] = set()


def _warn_unsupported_identifier(identifier: str) -> None:
    """Log once per length that identifiers of that shape are ignored."""

    if len(identifier) in _UNSUPPORTED_IDENTIFIER_LENGTHS:
        return
    _UNSUPPORTED_IDENTIFIER_LENGTHS.add(len(identifier))
    logger.warning(
        "Ignoring source material identifiers of length %d: only 13-character "
        "models and 16-character variants are products",
        len(identifier),
    )


def _fact_views(base_view: ViewKind) -> tuple[ViewKind, ViewKind]:
    """Return the source view and shared differences view for one fact."""

    return base_view, ViewKind.DIFFERENCES


def _assertions_for_fact(
    *,
    import_id: str,
    mapped: _MappedRecord,
    contracts: Mapping[str, FieldContract],
    recorded_at: datetime,
    subject_id: str | None,
    field_id: str,
    base_view: ViewKind,
    value: Any,
    raw_value: Any,
    unit: str | None = None,
    effective_from: datetime | None = None,
    effective_to: datetime | None = None,
    rule_version: str = MAPPING_VERSION,
    match_method: str = "direct",
    confidence: float = 1.0,
    inferred: bool = False,
    governance: GovernanceStatus = GovernanceStatus.APPROVED,
    derivation_by_view: Mapping[ViewKind, str | Sequence[str]] | None = None,
) -> list[FieldAssertion]:
    """Create source and differences assertions for one available field value."""

    if subject_id is None or _clean(value) is None:
        return []
    contract = contracts[field_id]
    validate_contract_shape(contract.field_type, value)
    normalized_value = _canonical(value)
    value_hash = _digest(normalized_value)
    assertions: list[FieldAssertion] = []
    for view in _fact_views(base_view):
        derivation: tuple[str, ...] = ()
        if derivation_by_view and view in derivation_by_view:
            inputs = derivation_by_view[view]
            derivation = (inputs,) if isinstance(inputs, str) else tuple(inputs)
        assertion_id = _stable_id(
            import_id,
            mapped.record.record_id,
            subject_id,
            field_id,
            view.value,
            value_hash,
            rule_version,
            derivation,
        )
        assertions.append(
            FieldAssertion(
                assertion_id=assertion_id,
                import_id=import_id,
                subject_id=subject_id,
                field_id=field_id,
                view=view,
                normalized_value=normalized_value,
                raw_value=_canonical(raw_value),
                value_hash=value_hash,
                source_snapshot_id=mapped.snapshot.snapshot_id,
                source_record_id=mapped.record.record_id,
                observed_at=mapped.snapshot.observed_at,
                recorded_at=recorded_at,
                unit=unit if unit is not None else contract.unit,
                granularity=contract.granularity,
                effective_from=_as_utc(effective_from),
                effective_to=_as_utc(effective_to),
                rule_version=rule_version,
                match_method=match_method,
                confidence=confidence,
                inferred=inferred,
                governance=governance,
                derivation_inputs=derivation,
            )
        )
    return assertions


def _care_indexes(
    records: Iterable[_MappedRecord],
    *,
    import_id: str | None = None,
    findings: list[ValidationFinding] | None = None,
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """Build internal-to-standard code and English care-label indexes.

    A care-code key defined twice with different values is ambiguous: the
    index used to keep the last row, so a duplicated row could silently
    redefine a care symbol (finding #13). Such keys are now left out (the
    care symbols that need them are not decoded) and, when ``findings`` is
    given, reported once as a WARNING ``AMBIGUOUS_CARE_CODE``. Identical
    duplicates are fine.

    Args:
        records: All mapped records of the import.
        import_id: Import the findings belong to (with ``findings``).
        findings: Optional import findings, extended in place. Pass it from
            one caller only, so each conflict is reported once.

    Returns:
        ``(internal_to_standard, english_labels)`` keyed by
        ``(care_type, code)``.
    """

    internal_to_standard: dict[tuple[str, str], str] = {}
    english_labels: dict[tuple[str, str], str] = {}
    conflicts: dict[tuple[str, tuple[str, str]], _MappedRecord] = {}

    def _put(index: dict[tuple[str, str], str], table: str, key: tuple[str, str], value: str, mapped: _MappedRecord) -> None:
        previous = index.get(key)
        if previous is not None and previous != value:
            conflicts.setdefault((table, key), mapped)
        index[key] = value

    for mapped in records:
        values = mapped.envelope.values
        if mapped.logical_source == "WRF_CARE_CODES":
            care_type = _text(values.get("Textile Care Types"))
            internal = _text(values.get("Int. Textile Care Code"))
            standard = _text(values.get("Std. Textile Care Code"))
            if care_type and internal and standard is not None:
                _put(internal_to_standard, "WRF_CARE_CODES", (care_type, internal), standard, mapped)
        elif (
            mapped.logical_source == "WRF_CCODES_REG_T"
            and _text(values.get("Language Key")) == "EN"
        ):
            care_type = _text(values.get("Textile Care Types"))
            standard = _text(values.get("Std. Textile Care Code"))
            label = _text(values.get("Description"))
            if care_type and standard is not None and label:
                _put(english_labels, "WRF_CCODES_REG_T", (care_type, standard), label, mapped)
    for (table, key), mapped in conflicts.items():
        index = internal_to_standard if table == "WRF_CARE_CODES" else english_labels
        index.pop(key, None)
        if findings is not None and import_id is not None:
            findings.append(
                ValidationFinding.create(
                    import_id,
                    FindingSeverity.WARNING,
                    "AMBIGUOUS_CARE_CODE",
                    (
                        f"{table} defines care type {key[0]!r} code {key[1]!r} with "
                        "different values; it is not used to decode care labels."
                    ),
                    snapshot_id=mapped.snapshot.snapshot_id,
                    record_id=mapped.record.record_id,
                )
            )
    return internal_to_standard, english_labels


def _fibre_description_index(
    records: Iterable[_MappedRecord],
) -> dict[str, tuple[str, _MappedRecord]]:
    """Return English fibre descriptions and their source records by code."""

    descriptions: dict[str, tuple[str, _MappedRecord]] = {}
    for mapped in records:
        values = mapped.envelope.values
        code = _text(values.get("Textile Fiber Code"))
        description = _text(values.get("Txtl. Fbr Code Desc."))
        if code is None or description is None:
            continue
        if mapped.logical_source == "WRF_FIBER_CODES":
            descriptions.setdefault(code, (description, mapped))
        elif (
            mapped.logical_source == "WRF_FIBER_CODEST"
            and _text(values.get("Language Key")) == "EN"
        ):
            descriptions[code] = (description, mapped)
    return descriptions


def _public_fibre_name(code: str, description: str | None) -> str:
    """Return the workbook-controlled fibre name for one governed source code.

    Args:
        code: SAP/label-supplier fibre code.
        description: English governed fibre description, when available.

    Returns:
        One allowed F023 value. Unsupported fibres use ``Other (specify)`` and
        retain their exact source label in assertion details.
    """

    normalized = re.sub(r"\s*\([^)]*\)\s*", "", description or "").casefold()
    aliases = {
        "cotton": "Cotton",
        "wool": "Wool",
        "silk": "Silk",
        "linen": "Linen/Flax",
        "flax": "Linen/Flax",
        "hemp": "Hemp",
        "viscose": "Viscose",
        "lyocell": "Lyocell",
        "modal": "Modal",
        "polyester": "Polyester (PET)",
        "polyamide": "Polyamide (Nylon 6/6.6)",
        "nylon": "Polyamide (Nylon 6/6.6)",
        "polypropylene": "Polypropylene",
        "acrylic": "Acrylic",
        "elastane": "Elastane",
        "cashmere": "Cashmere",
        "alpaca": "Alpaca",
        "bamboo viscose": "Bamboo viscose",
    }
    return aliases.get(normalized, "Other (specify)")


def _fibre_qualifier(description: str) -> str | None:
    """Return an explicit organic or recycled qualifier from a fibre label.

    Args:
        description: English fibre description from the governed SAP lookup.

    Returns:
        ``organic`` or ``recycled`` when stated, otherwise ``None``.
    """

    lowered = description.casefold()
    if "organic" in lowered:
        return "organic"
    if "recycled" in lowered:
        return "recycled"
    return None


# Bounds of certificate-text matching (finding #32: quadratic matching cost).
MAX_CERTIFICATE_TEXT_CHARS = 4000
MAX_CERTIFICATE_PERCENTAGES = 50


def _certificate_material_claims(
    text: str,
    descriptions: Mapping[str, tuple[str, Any]],
) -> list[dict[str, Any]]:
    """Extract percentage/material pairs using the governed fibre vocabulary.

    Args:
        text: One label-supplier ``CertTextN`` value.
        descriptions: Fibre code to English description and source-record pair.

    Returns:
        Ordered claims containing the percentage, normalized material name,
        matching fibre codes/descriptions, and nearby organic/recycled qualifier.
        Percentages without an unambiguous vocabulary material are omitted.

    Notes:
        Matching compares every percentage with every material mention, so
        the text is cut to ``MAX_CERTIFICATE_TEXT_CHARS`` and at most
        ``MAX_CERTIFICATE_PERCENTAGES`` percentages are matched (finding
        #32). Real certificate lines are far shorter.
    """

    text = text[:MAX_CERTIFICATE_TEXT_CHARS]
    percentages = list(CERTIFICATE_PERCENTAGE.finditer(text))[:MAX_CERTIFICATE_PERCENTAGES]
    if not percentages:
        return []

    lowered = text.casefold()
    mentions: dict[
        tuple[int, int, str], list[tuple[str, str, str | None]]
    ] = {}
    for code, (description, _) in descriptions.items():
        material_name = re.sub(r"\s*\([^)]*\)", "", description)
        material_name = material_name.replace("™", "").replace("*", "").strip()
        if not material_name:
            continue
        words = re.findall(r"[^\W_]+", material_name.casefold())
        if not words:
            continue
        pattern = re.compile(
            r"(?<!\w)" + r"[\W_]+".join(re.escape(word) for word in words) + r"(?!\w)"
        )
        for match in pattern.finditer(lowered):
            key = (match.start(), match.end(), material_name)
            mentions.setdefault(key, []).append(
                (code, description, _fibre_qualifier(description))
            )
    if not mentions:
        return []

    qualifier_mentions = [
        (match.start(), match.end(), "organic")
        for match in ORGANIC_QUALIFIER.finditer(text)
    ] + [
        (match.start(), match.end(), "recycled")
        for match in RECYCLED_QUALIFIER.finditer(text)
    ]
    available = list(mentions.items())
    claims: list[dict[str, Any]] = []
    for percentage_match in percentages:
        if not available:
            break

        def distance_to_percentage(
            item: tuple[tuple[int, int, str], list[tuple[str, str, str | None]]]
        ) -> tuple[int, int, int]:
            """Rank material mentions by distance, specificity, then position."""

            (start, end, material_name), _ = item
            if end <= percentage_match.start():
                distance = percentage_match.start() - end
            elif start >= percentage_match.end():
                distance = start - percentage_match.end()
            else:
                distance = 0
            return distance, -len(material_name), start

        mention_key, candidates = min(available, key=distance_to_percentage)
        if distance_to_percentage((mention_key, candidates))[0] > 96:
            continue
        start, end, material_name = mention_key
        available = [
            item
            for item in available
            if item[0][1] <= start or item[0][0] >= end
        ]
        span_start = min(start, percentage_match.start())
        span_end = max(end, percentage_match.end())
        nearby_qualifiers = sorted(
            (
                (
                    span_start - qualifier_end
                    if qualifier_end < span_start
                    else qualifier_start - span_end
                    if qualifier_start > span_end
                    else 0,
                    qualifier,
                )
                for qualifier_start, qualifier_end, qualifier in qualifier_mentions
            ),
            key=lambda item: (item[0], item[1]),
        )
        text_qualifier = (
            nearby_qualifiers[0][1]
            if nearby_qualifiers and nearby_qualifiers[0][0] <= 48
            else None
        )

        def candidate_rank(candidate: tuple[str, str, str | None]) -> tuple[int, str]:
            """Prefer the lookup variant matching the certificate qualifier."""

            code, _, qualifier = candidate
            if text_qualifier is not None:
                rank = 0 if qualifier == text_qualifier else 1 if qualifier is None else 2
            else:
                rank = 0 if qualifier is None else 1
            return rank, code

        best_rank = min(candidate_rank(candidate)[0] for candidate in candidates)
        matches = sorted(
            candidate
            for candidate in candidates
            if candidate_rank(candidate)[0] == best_rank
        )
        percentage = _number(percentage_match.group("percentage"))
        if percentage is None:
            continue
        claims.append(
            {
                "percentage": percentage,
                "material_name": material_name,
                "fibre_codes": [candidate[0] for candidate in matches],
                "fibre_descriptions": [candidate[1] for candidate in matches],
                "qualifier": text_qualifier,
            }
        )
    return claims


def _fibre_origin_evidence(
    fibre: Mapping[str, Any], description: str
) -> dict[str, Any] | None:
    """Return only explicit recycled/organic provenance encoded by a fibre label."""

    lowered = description.lower()
    declared_origin = (
        "recycled"
        if "recycled" in lowered
        else "organic"
        if "organic" in lowered
        else None
    )
    if declared_origin is None:
        return None
    return {
        **dict(fibre),
        "description": description,
        "declared_origin": declared_origin,
    }


def _known_model_ids(records: Iterable[_MappedRecord]) -> set[str]:
    """Return model identifiers established by product-facing source records."""

    models: set[str] = set()
    for mapped in records:
        values = mapped.envelope.values
        if mapped.logical_source == "LABEL_SUPPLIER":
            model = _model_id(values.get("Product number"))
        elif mapped.logical_source == "EKPO":
            model = (
                _model_id(values.get("Cross-plant CM") or values.get("Material#1"))
                if not _is_deleted(values.get("Deletion Indicator"))
                else None
            )
        elif mapped.logical_source == "MAST":
            material = _text(values.get("Material"))
            model = material if material and len(material) == 13 else None
        else:
            model = None
        if model:
            models.add(model)
    return models


def _decoded_care(
    codes: Mapping[str, Any],
    internal_to_standard: Mapping[tuple[str, str], str],
    english_labels: Mapping[tuple[str, str], str],
) -> list[dict[str, str]]:
    """Decode available care codes without inventing missing symbols or text."""

    decoded: list[dict[str, str]] = []
    for care_type, source_column, role in CARE_COLUMNS:
        internal = _text(codes.get(source_column))
        if internal is None:
            continue
        item = {
            "role": role,
            "care_type": care_type,
            "internal_code": internal,
        }
        standard = internal_to_standard.get((care_type, internal))
        if standard is not None:
            item["standard_code"] = standard
            label = english_labels.get((care_type, standard))
            if label is not None:
                item["label"] = label
        decoded.append(item)
    return decoded


def _mara_care_codes(value: Any) -> dict[str, str]:
    """Split a MARA care-code string into its six two-character source codes."""

    care_code = _text(value)
    if care_code is None:
        return {}
    if len(care_code) != 12:
        return {}
    return {
        source_column: care_code[index * 2 : index * 2 + 2]
        for index, (_, source_column, _) in enumerate(CARE_COLUMNS)
    }


def _wash_temperature(care: Iterable[Mapping[str, str]]) -> int | None:
    """Extract the declared wash temperature from a decoded wash label."""

    wash = next((item for item in care if item.get("role") == "wash"), None)
    if wash is None:
        return None
    match = TEMPERATURE.search(wash.get("label", ""))
    return int(match.group("temperature")) if match else None


def _label_supplier_composition(
    values: Mapping[str, Any],
) -> list[tuple[dict[str, Any], dict[str, Any] | None, Any, Any]]:
    """Unpivot label-supplier part/fibre columns without flattening component identity."""

    composition: list[tuple[dict[str, Any], dict[str, Any] | None, Any, Any]] = []
    for column, raw_code in values.items():
        match = FIBRE_COLUMN.fullmatch(column)
        fibre_code = _text(raw_code)
        if match is None or fibre_code is None:
            continue
        part_number = match.group("part")
        fibre_number = int(match.group("fibre"))
        part_code = _text(values.get(f"Part{part_number}"))
        raw_percentage = values.get(f"{column}Perc")
        percentage = _number(raw_percentage)
        identity = {
            "component_position": int(part_number),
            "component_code": part_code,
            "fibre_position": fibre_number,
            "fibre_code": fibre_code,
        }
        share = (
            {**identity, "percentage": percentage}
            if percentage is not None
            else None
        )
        composition.append((identity, share, raw_code, raw_percentage))
    return composition


def _add_finding_once(
    findings: list[ValidationFinding],
    emitted: set[tuple[str, str]],
    *,
    import_id: str,
    code: str,
    message: str,
    snapshot_id: str,
    severity: FindingSeverity = FindingSeverity.WARNING,
) -> None:
    """Append one source-level finding for a repeated semantic condition."""

    key = (snapshot_id, code)
    if key in emitted:
        return
    emitted.add(key)
    findings.append(
        ValidationFinding.create(
            import_id,
            severity,
            code,
            message,
            snapshot_id=snapshot_id,
        )
    )


def _validate_composition_totals(
    import_id: str,
    records: Iterable[_MappedRecord],
    findings: list[ValidationFinding],
) -> None:
    """Record component percentage totals that materially differ from 100%."""

    groups: dict[
        tuple[str, str, str, int | str],
        tuple[float, str | None],
    ] = {}
    for mapped in records:
        values = mapped.envelope.values
        if mapped.logical_source == "LABEL_SUPPLIER":
            subject = _model_id(values.get("Product number"))
            for _, share, _, _ in _label_supplier_composition(values):
                if subject is None or share is None:
                    continue
                key = (
                    mapped.snapshot.snapshot_id,
                    mapped.record.record_id,
                    subject,
                    share["component_position"],
                )
                total, record_id = groups.get(key, (0.0, mapped.record.record_id))
                groups[key] = (total + float(share["percentage"]), record_id)
        elif mapped.logical_source == "WRF_TEXTILE_FIBR":
            subject = _text(values.get("Material"))
            component = _text(values.get("Textile Component Position"))
            percentage = _number(values.get("Percentage Share"))
            if subject is None or component is None or percentage is None:
                continue
            key = (
                mapped.snapshot.snapshot_id,
                "",
                subject,
                component,
            )
            total, _ = groups.get(key, (0.0, None))
            groups[key] = (total + float(percentage), None)

    for (snapshot_id, _, subject, component), (total, record_id) in groups.items():
        if abs(total - 100.0) <= 0.01:
            continue
        findings.append(
            ValidationFinding.create(
                import_id,
                FindingSeverity.WARNING,
                "FIBRE_PERCENTAGE_TOTAL_MISMATCH",
                (
                    f"Fibre shares for {subject} component {component} total "
                    f"{total:g}% instead of 100%."
                ),
                snapshot_id=snapshot_id,
                record_id=record_id,
            )
        )
