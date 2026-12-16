"""Fixed current-portfolio queries comparing business keys across DPP models."""

from collections.abc import Sequence

from app.kg.rdf import BASE_IRI, resource_iri

# Each path ends at the shared business value, never a product-specific record.
RELATED_MATCHES = {
    "fibre": ("dpp:hasComponent/dpp:hasFibre/dpp:fibreType", "fibre_code"),
    "supplier": ("dpp:suppliedBy/rdfs:label", "supplier_name"),
    "facility": (None, "facility_identifier"),
    "origin": ("dpp:countryOfOrigin", "origin_code"),
    "brand": ("dpp:brand", "brand"),
    "category": ("dpp:category", "category"),
    "certification": ("dpp:hasCertification/dpp:certificationType", "certification_scheme"),
}
PREFIXES = (
    f"PREFIX dpp: <{BASE_IRI}>\n"
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
)


def _key_pattern(model: str, key: str, dimension: str, suffix: str) -> str:
    """Return the fixed value pattern for internal variables and one dimension.

    Inputs are server-owned SPARQL variable names, a supported dimension, and
    an assertion-variable suffix. Output binds a nonblank literal business key.
    """

    path, _ = RELATED_MATCHES[dimension]
    if path is None:
        # manufacturedAt currently includes supplier-derived placeholders; only
        # the governed facility identifier can establish shared site identity.
        pattern = (
            f"?facilityAssertion{suffix} dpp:assertionSubject {model} ;\n"
            '  dpp:fieldId "F056"^^xsd:string ; dpp:evidenceView "current"^^xsd:string ;\n'
            '  dpp:selected true ; dpp:governanceStatus "APPROVED"^^xsd:string ;\n'
            f"  dpp:assertionValue {key} ."
        )
    else:
        pattern = f"{model} {path} {key} ."
    return pattern + f'\nFILTER (isLiteral({key}) && REGEX(STR({key}), "\\\\S"))'


def build_related_product_query(
    product_model_id: str, dimension: str, *, limit: int = 100,
) -> str:
    """Build a SELECT matching other models on a recorded business key.

    Args:
        product_model_id: Focus model identifier, safely encoded as an IRI.
        dimension: One of the seven keys in RELATED_MATCHES.
        limit: Maximum product/key rows, from 1 through 100.

    Returns:
        Stable SELECT without dataset clauses; callers must apply the guard.

    Raises:
        ValueError: For unsupported dimensions or out-of-range row limits.
    """

    if dimension not in RELATED_MATCHES:
        raise ValueError(f"Unsupported related-product dimension: {dimension}")
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    source = resource_iri("product-model", product_model_id)
    return (
        PREFIXES
        + "SELECT DISTINCT ?relatedProduct ?relatedLabel ?sharedValue\nWHERE {\n"
        + f"  VALUES ?sourceProduct {{ <{source}> }}\n"
        + "  ?sourceProduct a dpp:ProductModel .\n"
        + _key_pattern("?sourceProduct", "?sharedValue", dimension, "Source")
        + "\n  ?relatedProduct a dpp:ProductModel .\n"
        + _key_pattern("?relatedProduct", "?sharedValue", dimension, "Related")
        + "\n  FILTER (?relatedProduct != ?sourceProduct)\n"
        + "  OPTIONAL { ?relatedProduct rdfs:label ?relatedLabel }\n}\n"
        + "ORDER BY STR(?relatedProduct) STR(?sharedValue)\n"
        + f"LIMIT {limit}"
    )


def validate_related_dimensions(dimensions: Sequence[str] | None) -> list[str]:
    """Validate and normalize an optional subset of related-product dimensions.

    Args:
        dimensions: Optional sequence of dimension keys. ``None`` selects all
            seven supported dimensions.

    Returns:
        Deduplicated list of canonical dimension names in requested order.

    Raises:
        ValueError: If an empty list or unsupported dimension name is supplied.
    """

    if dimensions is None:
        return list(RELATED_MATCHES)
    normalized = list(
        dict.fromkeys(
            str(item).strip().lower()
            for item in dimensions
            if str(item).strip()
        )
    )
    if not normalized:
        raise ValueError("At least one related-product dimension is required")
    invalid = [item for item in normalized if item not in RELATED_MATCHES]
    if invalid:
        raise ValueError(
            f"Unsupported related-product dimension(s): {', '.join(invalid)}. "
            f"Supported: {', '.join(RELATED_MATCHES)}"
        )
    return normalized


def build_related_coverage_query(
    product_model_id: str,
    dimensions: Sequence[str] | None = None,
) -> str:
    """Count portfolio, per-dimension model coverage, and focus keys in one query.

    Args:
        product_model_id: Focus model identifier, safely encoded as an IRI.
        dimensions: Optional subset of RELATED_MATCHES keys to include.

    Returns:
        Guard-ready grouped SELECT with at most sixteen rows: source/non-source
        groups for the selected dimensions plus the portfolio population.
    """

    selected = validate_related_dimensions(dimensions)
    source = resource_iri("product-model", product_model_id)
    branches = [
        '{ ?model a dpp:ProductModel ; dpp:identifier ?key . BIND("portfolio" AS ?dimension) }'
    ]
    for dimension in selected:
        branches.append(
            "{ ?model a dpp:ProductModel .\n"
            + _key_pattern("?model", "?key", dimension, "Coverage")
            + f'\nBIND("{dimension}" AS ?dimension) }}'
        )
    return (
        PREFIXES
        + "SELECT ?dimension ?isSource (COUNT(DISTINCT ?model) AS ?modelCount)\n"
        + "       (COUNT(DISTINCT ?key) AS ?keyCount)\nWHERE {\n"
        + f"VALUES ?source {{ <{source}> }}\n"
        + "\nUNION\n".join(branches)
        + "\nBIND(?model = ?source AS ?isSource)\n}\n"
        + "GROUP BY ?dimension ?isSource\nORDER BY ?dimension ?isSource\nLIMIT 100"
    )
