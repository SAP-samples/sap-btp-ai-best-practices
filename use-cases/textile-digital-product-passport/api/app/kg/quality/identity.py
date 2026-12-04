"""Resolve quality-report material ids to DPP product-subject IRIs.

A report may print several material ids and may identify only an eight-digit
article. Resolution therefore returns every matching ProductModel and
ProductVariant. Missing products remain attachable as dangling shared IRIs so a
later DPP import can complete the join without re-ingesting the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from app.kg.rdf import resource_iri

_MODEL_LENGTH = 13
_VARIANT_LENGTH = 16
_BASE_ARTICLE_LENGTH = 8
_DIGITS_RE = re.compile(r"^\d+$")
_TOKEN_SPLIT_RE = re.compile(r"[\s,]+")

SubjectKind = Literal["product-model", "product-variant"]


@dataclass(frozen=True)
class ProductLink:
    """One DPP product link resolved from a report material id.

    Attributes:
        subject_kind: DPP IRI kind for a model or variant.
        subject_id: Business identifier used to mint the shared IRI.
        subject_iri: Byte-identical product IRI used by the DPP graph.
        exists_in_active_dpp: Whether the repository currently contains it.
    """

    subject_kind: SubjectKind
    subject_id: str
    subject_iri: str
    exists_in_active_dpp: bool


@dataclass(frozen=True)
class ResolvedProducts:
    """Outcome of resolving every material id printed on a report.

    Attributes:
        material_ids: Non-empty comma/whitespace-separated tokens from the input.
        links: Deduplicated DPP product links in stable input/query order.
        finding: Job-row summary of linked, unlinked, and dangling subjects.
    """

    material_ids: list[str]
    links: list[ProductLink]
    finding: str | None

    @property
    def primary(self) -> ProductLink | None:
        """Return the first resolved link for the single-value job summary."""

        return self.links[0] if self.links else None


def resolve_product_subject(
    repository: Any,
    material_id: str | None,
) -> ResolvedProducts:
    """Resolve all printed material ids to DPP product-subject IRIs.

    Args:
        repository: Repository exposing product existence and article-prefix
            lookups.
        material_id: Verbatim extracted material-id field; it may contain more
            than one comma- or whitespace-separated id.

    Returns:
        Deduplicated product links plus a compact resolution summary.
    """

    tokens = [
        token
        for token in _TOKEN_SPLIT_RE.split((material_id or "").strip())
        if token
    ]
    if not tokens:
        return ResolvedProducts(
            material_ids=[],
            links=[],
            finding="Report carried no material id; sample is unlinked.",
        )

    links: list[ProductLink] = []
    issues: list[str] = []
    for token in tokens:
        token_links, issue = _resolve_token(repository, token)
        links.extend(token_links)
        if issue:
            issues.append(issue)

    links_by_iri: dict[str, ProductLink] = {}
    for link in links:
        current = links_by_iri.get(link.subject_iri)
        if current is None or (
            not current.exists_in_active_dpp and link.exists_in_active_dpp
        ):
            links_by_iri[link.subject_iri] = link
    deduplicated = list(links_by_iri.values())
    for link in deduplicated:
        finding = _dangling_finding(link)
        if finding:
            issues.append(finding)
    linked = ", ".join(
        f"{link.subject_kind}:{link.subject_id}" for link in deduplicated
    )
    summary = [f"Linked products: {linked}." if linked else "Linked products: none."]
    summary.extend(issues)
    return ResolvedProducts(
        material_ids=tokens,
        links=deduplicated,
        finding=" ".join(summary),
    )


def _resolve_token(
    repository: Any,
    material_id: str,
) -> tuple[list[ProductLink], str | None]:
    """Resolve one normalized material-id token and return any issue summary."""

    if not _DIGITS_RE.fullmatch(material_id):
        return [], f"Material id {material_id!r} is not all digits; left unlinked."

    length = len(material_id)
    if length == _MODEL_LENGTH:
        link = _model_link(repository, material_id)
        return [link], None
    if length == _VARIANT_LENGTH:
        link = _variant_link(repository, material_id)
        return [link], None
    if length == _BASE_ARTICLE_LENGTH:
        links = [
            _product_link(kind, subject_id, exists=True)
            for kind, subject_id in repository.subjects_with_article_prefix(
                material_id
            )
        ]
        if links:
            return links, None
        return [], f"Base article {material_id!r} has no matching DPP subjects."
    return [], (
        f"Material id {material_id!r} has an unrecognized length ({length}); "
        "expected 8, 13, or 16 digits. Left unlinked."
    )


def _model_link(repository: Any, model_id: str) -> ProductLink:
    """Return a ProductModel link and its current DPP existence flag."""

    return _product_link(
        "product-model",
        model_id,
        exists=repository.latest_dpp_version(model_id) is not None,
    )


def _variant_link(repository: Any, variant_id: str) -> ProductLink:
    """Return a ProductVariant link and its current DPP existence flag."""

    return _product_link(
        "product-variant",
        variant_id,
        exists=repository.subject_exists("variant", variant_id),
    )


def _product_link(
    subject_kind: SubjectKind,
    subject_id: str,
    *,
    exists: bool,
) -> ProductLink:
    """Mint one shared DPP product link from a validated subject identity."""

    return ProductLink(
        subject_kind=subject_kind,
        subject_id=subject_id,
        subject_iri=str(resource_iri(subject_kind, subject_id)),
        exists_in_active_dpp=exists,
    )


def _dangling_finding(link: ProductLink) -> str | None:
    """Return a finding when a valid product link is not yet present in DPP."""

    if link.exists_in_active_dpp:
        return None
    return (
        f"{link.subject_kind}:{link.subject_id} is not in the active DPP release; "
        "attached as a dangling represents link."
    )
