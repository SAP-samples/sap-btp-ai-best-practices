"""Deterministic read services shared by HTTP routes and KG agent tools.

The service deliberately keeps established retrieval patterns out of the LLM.
It executes fixed, guarded SPARQL at report grain and reuses the existing DPP
projection methods for product fields, history, and related-product reads.
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

from rdflib import Literal

from app.kg import field_authority
from app.kg import field_criticality
from app.kg.field_values import project_assertion_values
from app.kg.quality.dpp_view import QualityViewIndex, quality_dpp
from app.kg.quality.identity import resolve_product_subject
from app.kg.quality.rdf import quality_resource_iri
from app.kg.rdf import guard_select_query, resource_iri
from app.kg.related_queries import validate_related_dimensions
from app.kg.readiness import ReadinessConfig
from app.kg.readiness import NOT_APPLICABLE_STATUS
from app.kg.readiness import compute as compute_readiness
from app.kg.readiness import find_field_value as readiness_field_value
from app.kg.readiness import load_config as readiness_config
from app.kg.readiness import section_of as readiness_section

_FIELD_ID_RE = re.compile(r"^F\d{3}$", re.IGNORECASE)
_REPORT_NUMBER_RE = re.compile(r"^[A-Za-z0-9._/-]{1,64}$")
_PRODUCT_LENGTHS = {8, 13, 16}
_DEFAULT_PAGE_LIMIT = 50
_MAX_PAGE_LIMIT = 100
_OBSERVATION_KINDS = {"chemical", "colour_fastness", "physical"}
_EVIDENCE_VIEWS = ("current", "printed_label", "differences")
# Synthetic read-time view combining each field from its authoritative source.
# It is never a stored ViewKind: it is merged from the two real source views.
AUTHORITATIVE_VIEW = "authoritative"
_AUTHORITATIVE_SOURCE_VIEWS = ("current", "printed_label")
# Synthetic read-time view derived from committed lab quality reports. Like
# "authoritative" it is never stored or sent to HANA view queries; it is the
# third source the authoritative merge and the product comparison draw from.
QUALITY_VIEW = field_authority.QUALITY_VIEW
_FIELD_REQUEST_ALIASES = {
    "fiber composition": ("F023", "F024"),
    "fibre composition": ("F023", "F024"),
    "material composition": ("F023", "F024"),
    "vendor": ("F055",),
    "vendor name": ("F055",),
    "factory": ("F055", "F056", "F057"),
    "factory name": ("F055",),
}


@dataclass(frozen=True, slots=True)
class ReadResult:
    """Contain API data plus server-only evidence and query audit details.

    Attributes:
        data: Public response payload.
        evidence: Business-grain rows suitable for the final agent response.
        sources: Unique source descriptors derived from the evidence.
        queries: Exact guard-approved SPARQL statements, if SPARQL was needed.
        metadata: Structured request, pagination, and row-count audit metadata.
    """

    data: dict[str, Any]
    evidence: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    queries: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


# Minimum age of a portfolio snapshot before refresh=true rebuilds it.
PORTFOLIO_REFRESH_COOLDOWN = timedelta(seconds=60)

# Largest settings edit batch: one entry per DPP field (findings #29, #30).
MAX_FIELD_EDITS = 96


class KnowledgeGraphReadService:
    """Execute stable, validated KG reads without a model-generated query.

    Args:
        backend: Existing :class:`KnowledgeGraphBackend` facade. It supplies the
            active release, graph guard settings, and DPP projection methods.
    """

    def __init__(self, backend: Any) -> None:
        """Retain the application-owned backend used by every read operation."""

        self.backend = backend
        self.repository = backend.repository
        self.settings = backend.settings
        # Per-view portfolio snapshot cache. Building it loops get_dpp once per
        # model, so we compute it once and serve both /products and
        # /portfolio/readiness from it. Refreshed on TTL expiry or on demand.
        self._portfolio_cache: dict[str, dict[str, Any]] = {}
        self._portfolio_ttl = timedelta(hours=24)
        # Cached effective readiness policy (YAML base overlaid with the editable
        # DPP_KG_CRITICALITY_SETTINGS rows). Invalidated when criticality is edited.
        self._effective_config: ReadinessConfig | None = None
        # ponytail: one lock matches the single-worker deployment and avoids a
        # per-view lock registry until concurrent views are a measured bottleneck.
        self._portfolio_lock = threading.Lock()
        # Live index of quality-report-derived field values per model.
        self._quality_index = QualityViewIndex(self.repository)

    def resolve_product(self, identifier: str) -> ReadResult:
        """Resolve an 8-, 13-, or 16-digit identifier to active DPP subjects.

        Args:
            identifier: Base article, product-model, or product-variant number.

        Returns:
            Resolution payload with every matching model or variant.

        Raises:
            ValueError: If the identifier is not one supported numeric grain.
        """

        value = _validate_product_identifier(identifier)
        resolved = resolve_product_subject(self.repository, value)
        model_id = (
            value
            if len(value) == 13
            else value[:13]
            if len(value) == 16
            else None
        )
        variants: dict[str, dict[str, str | None]] = {}
        if model_id is not None:
            version = self.repository.latest_dpp_version(model_id)
            if version is not None:
                variants = {
                    item["variant_id"]: item
                    for item in self.repository.get_variant_summaries(
                        version["dpp_version_id"], model_id
                    )
                }
        matches = [
            {
                "subject_type": link.subject_kind.replace("product-", ""),
                "identifier": link.subject_id,
                "exists_in_active_dpp": link.exists_in_active_dpp,
                **(
                    {
                        "size": variants.get(link.subject_id, {}).get("size"),
                        "ean": variants.get(link.subject_id, {}).get("ean"),
                    }
                    if link.subject_kind == "product-variant"
                    else {}
                ),
            }
            for link in resolved.links
        ]
        if len(value) == 13:
            matches.extend(
                {
                    "subject_type": "variant",
                    "identifier": variant_id,
                    "exists_in_active_dpp": True,
                    "size": item.get("size"),
                    "ean": item.get("ean"),
                }
                for variant_id, item in variants.items()
            )
        data = {
            "identifier": value,
            "identifier_type": {8: "article", 13: "model", 16: "variant"}[
                len(value)
            ],
            "matches": matches,
            "finding": resolved.finding,
        }
        return ReadResult(
            data=data,
            evidence=matches,
            metadata={"identifier": value, "match_count": len(matches)},
        )

    def selected_dpp_fields(
        self,
        *,
        model_id: str,
        fields: Sequence[str],
        view: str,
        variant_id: str | None = None,
    ) -> ReadResult:
        """Return selected DPP fields resolved from IDs or business names.

        Args:
            model_id: Exact 13-digit product-model identifier.
            fields: One to twenty F identifiers or exact/partial field names.
            view: Existing evidence-selection view.
            variant_id: Optional 16-digit variant projection.

        Returns:
            DPP metadata plus only the resolved requested fields.

        Raises:
            ValueError: For invalid identifiers, views, or field selection.
            KeyError: If the model or variant projection is unavailable.
        """

        model = _validate_model_id(model_id)
        variant = _validate_variant_of(model, variant_id) if variant_id else None
        selected_view = _validate_view(view)
        requested = _validate_field_requests(fields)
        dpp = self.backend.get_dpp(
            model_id=model,
            view=selected_view,
            variant_id=variant,
            as_of=None,
        )
        resolved_ids, unresolved = _resolve_field_requests(
            requested, dpp.get("fields", [])
        )
        selected = [
            item for item in dpp.get("fields", []) if item.get("field_id") in resolved_ids
        ]
        data = {
            key: value
            for key, value in dpp.items()
            if key != "fields"
        }
        data.update(
            {
                "requested_fields": requested,
                "resolved_field_ids": resolved_ids,
                "unresolved_fields": unresolved,
                "fields": selected,
            }
        )
        sources = _field_sources(selected)
        return ReadResult(
            data=data,
            evidence=[_compact_field_evidence(item) for item in selected],
            sources=sources,
            metadata={
                "model_id": model,
                "variant_id": variant,
                "view": selected_view,
                "requested_fields": requested,
                "resolved_field_ids": resolved_ids,
                "unresolved_fields": unresolved,
            },
        )

    def field_history(
        self,
        *,
        model_id: str,
        field_id: str,
        view: str,
    ) -> ReadResult:
        """Return immutable revision history for one validated DPP field.

        Args:
            model_id: Exact 13-digit product-model identifier.
            field_id: Exact F identifier.
            view: Existing evidence-selection view.

        Returns:
            Existing field-history payload and compact revision evidence.
        """

        model = _validate_model_id(model_id)
        field_value = _validate_field_id(field_id)
        selected_view = _validate_view(view)
        data = self.backend.get_field_history(
            model_id=model,
            field_id=field_value,
            view=selected_view,
        )
        evidence = [
            {
                "revision_id": item.get("revision_id"),
                "revision_number": item.get("revision_number"),
                "governance_status": item.get("governance_status"),
                "created_at": item.get("created_at"),
                "assertion_count": len(item.get("assertions", [])),
            }
            for item in data.get("revisions", [])
        ]
        return ReadResult(
            data=data,
            evidence=evidence,
            metadata={"model_id": model, "field_id": field_value, "view": selected_view},
        )

    def related_products(
        self, *, model_id: str, dimensions: Sequence[str] | None = None
    ) -> ReadResult:
        """Return current related models and their business-key coverage.

        Args:
            model_id: Exact 13-digit product-model identifier.
            dimensions: Optional subset of related-product dimensions.

        Returns:
            Existing related-product response and one evidence row per product.
        """

        model = _validate_model_id(model_id)
        selected = (
            validate_related_dimensions(dimensions)
            if dimensions is not None
            else None
        )
        data = (
            self.backend.get_related(model_id=model, dimensions=selected)
            if selected is not None
            else self.backend.get_related(model_id=model)
        )
        return ReadResult(
            data=data,
            evidence=[dict(item) for item in data.get("related", [])],
            metadata={
                "model_id": model,
                "related_count": len(data.get("related", [])),
                **{key: data[key] for key in (
                    "dimensions", "view", "total_models", "coverage", "complete", "warnings"
                ) if key in data},
            },
        )

    def carbon_footprint_coverage(self) -> ReadResult:
        """List every active DPP model with stored purchase-order CO2 evidence.

        Returns:
            One row per model with distinct variant and purchase-order-item
            counts. The result is a complete model discovery set while it stays
            below the server-owned SPARQL row limit.
        """

        rows, query = self._select(
            """
            PREFIX dpp: <urn:dpp:kg:>
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            SELECT ?model ?modelLabel
                   (COUNT(DISTINCT ?variant) AS ?variantCount)
                   (COUNT(DISTINCT ?purchaseOrderItem) AS ?purchaseOrderItemCount)
            WHERE {
              ?model a dpp:ProductModel ;
                     dpp:hasVariant ?variant .
              OPTIONAL { ?model rdfs:label ?modelLabel . }
              ?variant dpp:appearsOn ?purchaseOrderItem .
              ?purchaseOrderItem dpp:co2TotalTonnes ?co2TotalTonnes .
            }
            GROUP BY ?model ?modelLabel
            ORDER BY STR(?model)
            """
        )
        coverage = [
            {
                "model_id": str(row.get("model") or "").rsplit(
                    "product-model:", 1
                )[-1],
                "model_name": row.get("modelLabel"),
                "variant_count": int(row.get("variantCount") or 0),
                "purchase_order_item_count": int(
                    row.get("purchaseOrderItemCount") or 0
                ),
            }
            for row in rows
            if row.get("model")
        ]
        return ReadResult(
            data={"models": coverage, "total": len(coverage)},
            evidence=coverage,
            queries=(query,),
            metadata={
                "total": len(coverage),
                "complete": len(rows) < self.settings.sparql_row_limit,
            },
        )

    def _dpp_with_contract_meta(
        self,
        *,
        model_id: str,
        view: str,
        variant_id: str | None,
        as_of: Any = None,
    ) -> dict[str, Any]:
        """Return a DPP projection enriched with per-field contract metadata.

        Readiness needs ``poc_disposition`` and the raw contract ``Section``.
        ``get_dpp`` already loads the contract, so this requests those fields in
        the same read instead of issuing a second HANA query per product.

        Args:
            model_id: Exact 13-digit product-model identifier.
            view: Evidence view.
            variant_id: Optional 16-digit variant projection.
            as_of: Optional historical cutoff.

        Returns:
            The ``get_dpp`` dict with contract metadata on each field.
        """

        dpp = self.backend.get_dpp(
            model_id=model_id,
            view=view,
            variant_id=variant_id,
            as_of=as_of,
            include_contract_meta=True,
        )
        return dpp

    def _authoritative_dpp(
        self,
        *,
        model_id: str,
        variant_id: str | None,
        as_of: Any = None,
    ) -> dict[str, Any]:
        """Return the synthetic authoritative projection for one subject.

        Loads the two source views in one backend call and merges each field
        from its authoritative source (with fallback), applying the persisted
        per-field authority policy. Never issues an ``authoritative`` view read
        against the backend, which only knows the three stored views.

        Args:
            model_id: Exact 13-digit product-model identifier.
            variant_id: Optional 16-digit variant projection.
            as_of: Optional historical cutoff.

        Returns:
            A DPP projection whose fields carry the merged authoritative value
            plus ``authoritative_source``/``resolved_source``/``source_comment``.
        """

        dpps = self.backend.get_dpp_views(
            model_id=model_id,
            views=_AUTHORITATIVE_SOURCE_VIEWS,
            variant_id=variant_id,
            as_of=as_of,
            include_contract_meta=True,
        )
        source_overrides, comment_overrides = _authority_maps(
            self.repository.get_field_authority()
        )
        dpps[QUALITY_VIEW] = self._quality_dpp(dpps["current"], as_of=as_of)
        return _merge_authoritative_projection(
            dpps, source_overrides, comment_overrides
        )

    def _quality_dpp(
        self, template_dpp: Mapping[str, Any], *, as_of: Any = None
    ) -> dict[str, Any]:
        """Return the synthetic quality-report projection for one subject.

        Args:
            template_dpp: A stored-view projection of the subject (S/4
                ``current``) supplying field order and contract metadata.
            as_of: Optional historical cutoff on report commit time.

        Returns:
            DPP-shaped dict with ``view = "quality_report"``; quality values are
            model-level, so a variant projection gets its model's values.
        """

        return quality_dpp(
            template_dpp,
            self._quality_index.values_for(str(template_dpp["model_id"]), as_of),
        )

    def export_dpp(
        self,
        *,
        model_id: str,
        view: str = "authoritative",
        variant_id: str | None = None,
        as_of: Any = None,
        envelope: bool = False,
        include_missing: bool = False,
    ) -> ReadResult:
        """Assemble a product's full DPP as a section-grouped JSON object.

        Shapes the existing DPP projection into an export document; issues no new
        graph reads beyond the one projection. Two shapes:

        - ``envelope=False`` (default): a clean spec object mapping each normalized
          field name to its selected value, grouped by DPP section. Only fields with an
          AVAILABLE value are included unless ``include_missing`` is set.
        - ``envelope=True``: each field becomes a governed record
          (value, details, value_status, governance_status, provenance, unit) and the
          document carries view/as_of/contract_hash/generated_at, for audit.

        Section grouping uses the same source as readiness (the contract
        ``Section`` value), so export and readiness always agree on membership.

        Args:
            model_id: Exact 13-digit product-model identifier.
            view: Evidence view.
            variant_id: Optional 16-digit variant projection.
            as_of: Optional historical cutoff.
            envelope: Include the governed envelope per field when True.
            include_missing: Include non-AVAILABLE fields (clean shape only).

        Returns:
            The export document under ``data``.

        Raises:
            KeyError: If the model/variant projection is unavailable.
            ValueError: For invalid identifiers or view.
        """

        model = _validate_model_id(model_id)
        variant = _validate_variant_of(model, variant_id) if variant_id else None
        selected_view = _validate_view(view)
        config = self._effective_readiness_config()
        if selected_view == AUTHORITATIVE_VIEW:
            dpp = self._authoritative_dpp(
                model_id=model, variant_id=variant, as_of=as_of
            )
        else:
            dpp = self._dpp_with_contract_meta(
                model_id=model,
                view=selected_view,
                variant_id=variant,
                as_of=as_of,
            )

        fields = dpp.get("fields", [])
        field_keys: dict[str, str] = {}
        export_keys: set[str] = set()
        for field_item in fields:
            field_key = _export_field_key(field_item.get("name"))
            if field_key in export_keys:
                raise ValueError(f"Duplicate normalized export field name: {field_key}")
            export_keys.add(field_key)
            field_keys[str(field_item.get("field_id"))] = field_key

        sections: dict[str, dict[str, Any]] = {}
        for field_item in fields:
            status = str(field_item.get("value_status", "MISSING")).strip().upper()
            if not envelope and not include_missing and status != "AVAILABLE":
                continue
            section = readiness_section(field_item, config)
            field_key = field_keys[str(field_item.get("field_id"))]
            bucket = sections.setdefault(section, {})
            if envelope:
                bucket[field_key] = {
                    "value": field_item.get("value"),
                    "value_status": status,
                    "governance_status": field_item.get("governance_status"),
                    "unit": field_item.get("unit"),
                    "details": field_item.get("details"),
                    "provenance": field_item.get("provenance", []),
                }
            else:
                bucket[field_key] = field_item.get("value")

        data: dict[str, Any] = {
            "model_id": model,
            "variant_id": variant,
            "dpp_uuid": dpp.get("dpp_uuid"),
            "version": dpp.get("version"),
            "issued_at": dpp.get("issued_at"),
            "sections": sections,
        }
        if envelope:
            data.update(
                {
                    "view": selected_view,
                    "as_of": as_of,
                    "contract_hash": dpp.get("contract_hash"),
                    "updated_at": dpp.get("updated_at"),
                    "envelope": True,
                }
            )
        return ReadResult(
            data=data,
            metadata={
                "model_id": model,
                "variant_id": variant,
                "view": selected_view,
                "envelope": envelope,
            },
        )

    def product_readiness(
        self,
        *,
        model_id: str,
        view: str = "authoritative",
        variant_id: str | None = None,
    ) -> ReadResult:
        """Return the readiness breakdown for one product model or variant.

        Args:
            model_id: Exact 13-digit product-model identifier.
            view: Combined authoritative or one stored evidence view.
            variant_id: Optional 16-digit variant projection.

        Returns:
            Overall readiness, value-status histogram, and per-section detail.

        Raises:
            KeyError: If the model/variant projection is unavailable.
            ValueError: For invalid identifiers or view.
        """

        model = _validate_model_id(model_id)
        variant = _validate_variant_of(model, variant_id) if variant_id else None
        selected_view = _validate_view(view)
        if selected_view == AUTHORITATIVE_VIEW:
            dpp = self._authoritative_dpp(model_id=model, variant_id=variant)
        else:
            dpp = self._dpp_with_contract_meta(
                model_id=model,
                view=selected_view,
                variant_id=variant,
            )
        config = self._effective_readiness_config()
        result = compute_readiness(dpp, config)
        data = {
            "model_id": model,
            "variant_id": variant,
            "view": selected_view,
            "config_version": config.version,
            "identity": _readiness_identity(dpp, config),
            "overall": _overall_summary(result),
            "by_status": result.by_status,
            "sections": result.sections,
        }
        return ReadResult(
            data=data,
            metadata={
                "model_id": model,
                "variant_id": variant,
                "view": selected_view,
                "is_ready": result.is_ready,
                "critical_gaps": result.critical_gaps,
            },
        )

    def product_readiness_comparison(
        self,
        *,
        model_id: str,
        variant_id: str | None = None,
    ) -> ReadResult:
        """Return aligned authoritative and source readiness in one load.

        Args:
            model_id: Exact 13-digit product-model identifier.
            variant_id: Optional exact 16-digit variant projection.

        Returns:
            Joined overall, section, and field comparison data.

        Raises:
            KeyError: If the model/variant projection is unavailable.
            ValueError: For invalid identifiers.
        """

        model = _validate_model_id(model_id)
        variant = _validate_variant_of(model, variant_id) if variant_id else None
        dpps = self.backend.get_dpp_views(
            model_id=model,
            views=_EVIDENCE_VIEWS,
            variant_id=variant,
            as_of=None,
            include_contract_meta=True,
        )
        source_overrides, comment_overrides = _authority_maps(
            self.repository.get_field_authority()
        )
        dpps[QUALITY_VIEW] = self._quality_dpp(dpps["current"])
        dpps[AUTHORITATIVE_VIEW] = _merge_authoritative_projection(
            {view: dpps[view] for view in (*_AUTHORITATIVE_SOURCE_VIEWS, QUALITY_VIEW)},
            source_overrides,
            comment_overrides,
        )
        comparison_views = (AUTHORITATIVE_VIEW, *_EVIDENCE_VIEWS, QUALITY_VIEW)
        config = self._effective_readiness_config()
        results = {
            view: compute_readiness(dpps[view], config)
            for view in comparison_views
        }
        section_maps = {
            view: {section["section"]: section for section in results[view].sections}
            for view in comparison_views
        }
        field_maps = {
            view: {
                field["field_id"]: field
                for section in results[view].sections
                for field in section["fields"]
            }
            for view in comparison_views
        }
        missing_field_ids = sorted(
            {
                field_id
                for view in _EVIDENCE_VIEWS
                for field_id, field in field_maps[view].items()
                if str(field.get("value_status") or "MISSING").upper() == "MISSING"
            }
        )
        dpp_version = self.repository.latest_dpp_version(model)
        if dpp_version is None:
            raise KeyError(model)
        variant_availability = self.repository.get_variant_field_availability(
            dpp_version["dpp_version_id"],
            model,
            _EVIDENCE_VIEWS,
            missing_field_ids,
        )
        variant_labels = {
            item["variant_id"]: item
            for item in self.repository.get_variant_summaries(
                dpp_version["dpp_version_id"], model
            )
        }
        sections: list[dict[str, Any]] = []
        for current_section in results["current"].sections:
            label = current_section["section"]
            fields = []
            for current_field in current_section["fields"]:
                field_id = current_field["field_id"]
                evidence = {
                    view: {
                        **field_maps[view][field_id],
                        "available_at_variants": _available_at_variants(
                            variant_availability.get(view, {}).get(field_id, []),
                            variant_labels,
                            selected_variant=variant,
                        ),
                    }
                    for view in _EVIDENCE_VIEWS
                }
                # Quality values are model-level: no per-variant availability.
                evidence[QUALITY_VIEW] = {
                    **field_maps[QUALITY_VIEW][field_id],
                    "available_at_variants": [],
                }
                source, comment = _field_source_comment(
                    field_id, source_overrides, comment_overrides
                )
                merged = _authoritative_field(evidence, source, comment)
                authoritative = {
                    **field_maps[AUTHORITATIVE_VIEW][field_id],
                    "available_at_variants": merged.get("available_at_variants", []),
                }
                fields.append(
                    {
                        "field_id": field_id,
                        "name": current_field.get("name"),
                        "unit": current_field.get("unit"),
                        "evidence": evidence,
                        "comparison_status": _comparison_status(evidence),
                        "authoritative_source": merged["authoritative_source"],
                        "resolved_source": merged["resolved_source"],
                        "source_comment": comment,
                        "authoritative": authoritative,
                    }
                )
            sections.append(
                {
                    "section": label,
                    "readiness": {
                        view: _section_summary(section_maps[view][label])
                        for view in comparison_views
                    },
                    "fields": fields,
                }
            )

        identity = _readiness_identity(dpps[AUTHORITATIVE_VIEW], config)
        data = {
            "model_id": model,
            "variant_id": variant,
            "config_version": config.version,
            "identity": identity,
            "overall": {
                view: _overall_summary(results[view])
                for view in comparison_views
            },
            "sections": sections,
        }
        return ReadResult(
            data=data,
            metadata={
                "model_id": model,
                "variant_id": variant,
                "views": list(comparison_views),
            },
        )

    def _portfolio_snapshot(
        self, view: str, *, refresh: bool = False
    ) -> dict[str, Any]:
        """Return the cached per-view portfolio snapshot, rebuilding if needed.

        Building the snapshot uses bounded bulk HANA reads for versions, shared
        contracts, approved values, and candidate statuses. The result is cached
        per evidence view for ``_portfolio_ttl`` and reused by both
        ``list_products`` and ``portfolio_readiness``. ``refresh=True`` forces a
        rebuild (the manual refresh button).

        Args:
            view: Validated evidence view (cache key).
            refresh: Rebuild even when a fresh snapshot exists.

        Returns:
            ``{products, by_section, built_at, view}`` where ``products`` holds
            one summary dict per model.
        """

        requested_at = datetime.now(timezone.utc)
        # A forced refresh of a snapshot younger than the cooldown serves that
        # snapshot, so callers cannot trigger rebuilds back to back (finding
        # #33). Imports and settings changes clear the cache explicitly.
        max_age = PORTFOLIO_REFRESH_COOLDOWN if refresh else self._portfolio_ttl
        cached = self._portfolio_cache.get(view)
        if cached is not None and requested_at - cached["built_at"] < max_age:
            return cached

        with self._portfolio_lock:
            cached = self._portfolio_cache.get(view)
            now = datetime.now(timezone.utc)
            if cached is not None and (
                now - cached["built_at"] < max_age
                or (refresh and cached["built_at"] >= requested_at)
            ):
                return cached

            authoritative = view == AUTHORITATIVE_VIEW
            model_ids = self.repository.list_model_ids()
            active = self.repository.get_release(as_of=None)
            versions = (
                self.repository.latest_dpp_versions(model_ids) if active else {}
            )
            version_ids = [item["dpp_version_id"] for item in versions.values()]
            field_inputs: Mapping[str, Any] = {}
            quality_index: Mapping[str, Any] = {}
            current_inputs: Mapping[str, Any] = {}
            printed_inputs: Mapping[str, Any] = {}
            source_overrides: dict[str, str] = {}
            comment_overrides: dict[str, str | None] = {}
            if active and authoritative:
                # Authoritative view merges both source views per field, so both
                # bulk reads are needed; the merge reuses the detail-path helper.
                current_inputs = self.repository.get_portfolio_field_inputs(
                    version_ids, active["import_id"], "current"
                )
                printed_inputs = self.repository.get_portfolio_field_inputs(
                    version_ids, active["import_id"], "printed_label"
                )
                source_overrides, comment_overrides = _authority_maps(
                    self.repository.get_field_authority()
                )
                quality_index = self._quality_index.index()
            elif active:
                field_inputs = self.repository.get_portfolio_field_inputs(
                    version_ids, active["import_id"], view
                )
            contracts_by_hash: dict[str, list[dict[str, Any]]] = {}
            config = self._effective_readiness_config()
            # Variant-only-critical fields never block model readiness, but a
            # size variant missing one is surfaced as a separate gap count.
            variant_gap_counts = (
                self._variant_gap_counts(
                    version_ids, config.variant_field_ids, view
                )
                if active
                else {}
            )
            products: list[dict[str, Any]] = []
            section_critical_present: dict[str, int] = {}
            section_critical_total: dict[str, int] = {}
            section_non_critical_gaps: dict[str, int] = {}
            for model_id in model_ids:
                version = versions.get(model_id)
                if version is None:
                    continue
                contract_hash = str(version["contract_hash"])
                contracts = contracts_by_hash.get(contract_hash)
                if contracts is None:
                    contracts = self.repository.get_contracts(contract_hash)
                    contracts_by_hash[contract_hash] = contracts
                if authoritative:
                    current_dpp = _portfolio_projection(
                        model_id=model_id,
                        view="current",
                        version=version,
                        contracts=contracts,
                        field_inputs=current_inputs.get(model_id, {}),
                    )
                    printed_dpp = _portfolio_projection(
                        model_id=model_id,
                        view="printed_label",
                        version=version,
                        contracts=contracts,
                        field_inputs=printed_inputs.get(model_id, {}),
                    )
                    dpp = _merge_authoritative_projection(
                        {
                            "current": current_dpp,
                            "printed_label": printed_dpp,
                            QUALITY_VIEW: quality_dpp(
                                current_dpp, quality_index.get(model_id, {})
                            ),
                        },
                        source_overrides,
                        comment_overrides,
                    )
                else:
                    dpp = _portfolio_projection(
                        model_id=model_id,
                        view=view,
                        version=version,
                        contracts=contracts,
                        field_inputs=field_inputs.get(model_id, {}),
                    )
                result = compute_readiness(dpp, config)
                products.append(
                    {
                        "model_id": model_id,
                        "version": dpp.get("version"),
                        "issued_at": dpp.get("issued_at"),
                        "updated_at": dpp.get("updated_at"),
                        "name": readiness_field_value(dpp, config.name_field_id),
                        "supplier": readiness_field_value(
                            dpp, config.supplier_field_id
                        ),
                        "category": readiness_field_value(
                            dpp, config.category_field_id
                        ),
                        "readiness": {
                            "is_ready": result.is_ready,
                            "critical_present": result.critical_present,
                            "critical_total": result.critical_total,
                            "critical_gaps": result.critical_gaps,
                            "non_critical_gaps": result.non_critical_gaps,
                            "variant_critical_gaps": variant_gap_counts.get(
                                model_id, 0
                            ),
                        },
                    }
                )
                for section in result.sections:
                    label = section["section"]
                    section_critical_present[label] = (
                        section_critical_present.get(label, 0)
                        + section["critical_present"]
                    )
                    section_critical_total[label] = (
                        section_critical_total.get(label, 0)
                        + section["critical_total"]
                    )
                    section_non_critical_gaps[label] = (
                        section_non_critical_gaps.get(label, 0)
                        + section["non_critical_gaps"]
                    )

            snapshot = {
                "products": products,
                "section_critical_present": section_critical_present,
                "section_critical_total": section_critical_total,
                "section_non_critical_gaps": section_non_critical_gaps,
                "variant_critical_gaps": sum(variant_gap_counts.values()),
                "built_at": datetime.now(timezone.utc),
                "view": view,
                "config_version": config.version,
            }
            self._portfolio_cache[view] = snapshot
            return snapshot

    def clear_portfolio_cache(self) -> None:
        """Invalidate every evidence-view snapshot after a successful DPP write."""

        with self._portfolio_lock:
            self._portfolio_cache.clear()

    def _effective_readiness_config(self) -> ReadinessConfig:
        """Return the active readiness policy, criticality overlaid from HANA.

        The YAML file (`readiness_config`) provides the base policy — version,
        semantics, and section overrides — and seeds the editable
        ``DPP_KG_CRITICALITY_SETTINGS`` table at bootstrap. When that table has
        rows, its MODEL/VARIANT levels replace the YAML critical sets, and its
        ``empty_not_applicable`` flags replace the YAML not-applicable list, so
        edits on the settings page take effect without a re-import. An empty table falls
        back to the YAML sets. Cached in-process; cleared by
        :meth:`clear_field_policy_cache` on a criticality edit.

        Returns:
            The effective :class:`ReadinessConfig`.
        """

        if self._effective_config is not None:
            return self._effective_config
        base = readiness_config()
        stored = self.repository.get_field_criticality()
        rows = {
            str(row.get("field_id")): str(row.get("criticality")) for row in stored
        }
        if not rows:
            self._effective_config = base
            return base
        model_ids, variant_ids = field_criticality.split_levels(rows)
        # The "empty is not applicable" flag lives in the same table, so once
        # the table is seeded it fully replaces the YAML list as well.
        not_applicable_ids = frozenset(
            field_criticality.normalize_field_id(row.get("field_id"))
            for row in stored
            if row.get("empty_not_applicable")
        )
        self._effective_config = replace(
            base,
            model_field_ids=model_ids,
            variant_field_ids=variant_ids,
            not_applicable_field_ids=not_applicable_ids,
        )
        return self._effective_config

    def clear_field_policy_cache(self) -> None:
        """Drop the cached effective policy and every portfolio snapshot.

        Called after a criticality edit so the next readiness read reflects the
        new policy at both product and portfolio grain.
        """

        self._effective_config = None
        self.clear_portfolio_cache()

    def _variant_gap_counts(
        self,
        version_ids: Sequence[str],
        variant_field_ids: frozenset[str],
        view: str,
    ) -> dict[str, int]:
        """Count per-model size-variant misses of variant-critical fields.

        For each model, a "variant gap" is one (variant, variant-critical field)
        pair where that variant has no approved value for the field. Models with
        no variants contribute zero. For the authoritative view a variant is
        considered covered if either source view supplies the field (matching the
        authoritative fallback).

        Args:
            version_ids: Latest immutable DPP versions in the snapshot.
            variant_field_ids: The effective variant-critical field set.
            view: Portfolio evidence view.

        Returns:
            ``model_id -> variant_critical_gap_count`` (only non-empty entries).
        """

        fields = sorted(variant_field_ids)
        if not fields or not version_ids:
            return {}
        if view == AUTHORITATIVE_VIEW:
            data = _merge_variant_availability(
                self.repository.get_variant_field_availability_bulk(
                    version_ids, fields, source_view
                )
                for source_view in _AUTHORITATIVE_SOURCE_VIEWS
            )
        else:
            data = self.repository.get_variant_field_availability_bulk(
                version_ids, fields, view
            )

        counts: dict[str, int] = {}
        for model_id, entry in data.items():
            num_variants = len(set(entry.get("variant_ids", []) or []))
            if num_variants == 0:
                continue
            available = entry.get("available", {}) or {}
            gaps = 0
            for field_id in fields:
                covered = len(set(available.get(field_id, []) or []))
                gaps += max(0, num_variants - covered)
            if gaps:
                counts[model_id] = gaps
        return counts

    def list_products(
        self,
        *,
        view: str = "authoritative",
        offset: int = 0,
        limit: int = 50,
        search: str | None = None,
        refresh: bool = False,
    ) -> ReadResult:
        """Return every product model with a readiness and label summary.

        Served from the cached portfolio snapshot (see ``_portfolio_snapshot``);
        pass ``refresh=True`` to rebuild it. Supplier/category/name labels are
        read from the same projection the snapshot already fetched.

        Args:
            view: Evidence view applied to every product.
            offset: Number of models to skip (stable id ordering).
            limit: Maximum number of models to return.
            search: Optional case-insensitive model/name/supplier/category term.
            refresh: Force a snapshot rebuild before serving.

        Returns:
            One summary row per product plus the total model count.
        """

        selected_view = _validate_view(view)
        snapshot = self._portfolio_snapshot(selected_view, refresh=refresh)
        all_products = _filter_portfolio_products(snapshot["products"], search)
        total = len(all_products)
        start = max(offset, 0)
        window = all_products[start : start + max(limit, 0)]
        data = {
            "products": window,
            "total": total,
            "view": selected_view,
            "config_version": snapshot["config_version"],
            "built_at": snapshot["built_at"],
        }
        return ReadResult(
            data=data,
            metadata={"total": total, "returned": len(window), "search": search},
        )

    def portfolio_readiness(
        self,
        *,
        view: str = "authoritative",
        offset: int = 0,
        limit: int = 50,
        search: str | None = None,
        refresh: bool = False,
    ) -> ReadResult:
        """Return portfolio aggregates and a bounded product-summary page.

        Served from the same cached snapshot as ``list_products`` so aggregate
        and per-product numbers can never diverge and the screen loads instantly
        on revisit. ``refresh=True`` forces a rebuild.

        Args:
            view: Evidence view applied to every product.
            offset: Number of stable model rows to skip.
            limit: Maximum product rows included with the aggregates.
            search: Optional case-insensitive model/name/supplier/category term.
            refresh: Force a snapshot rebuild before serving.

        Returns:
            Product count, Ready/Blocked totals, critical/non-critical gaps,
            section counts, and one bounded product-summary page.
        """

        selected_view = _validate_view(view)
        snapshot = self._portfolio_snapshot(selected_view, refresh=refresh)
        products = snapshot["products"]
        matched_products = _filter_portfolio_products(products, search)
        ready_products = sum(product["readiness"]["is_ready"] for product in products)
        section_present = snapshot["section_critical_present"]
        section_total = snapshot["section_critical_total"]
        section_other_gaps = snapshot["section_non_critical_gaps"]
        by_section = [
            {
                "section": label,
                "critical_present": section_present[label],
                "critical_total": section_total[label],
                "critical_gaps": section_total[label] - section_present[label],
                "non_critical_gaps": section_other_gaps[label],
            }
            for label in sorted(section_total)
        ]
        data = {
            "products_total": len(products),
            "matched_total": len(matched_products),
            "products": matched_products[
                max(offset, 0) : max(offset, 0) + max(limit, 0)
            ],
            "ready_products": ready_products,
            "blocked_products": len(products) - ready_products,
            "critical_gaps": sum(
                product["readiness"]["critical_gaps"] for product in products
            ),
            "non_critical_gaps": sum(
                product["readiness"]["non_critical_gaps"] for product in products
            ),
            "variant_critical_gaps": snapshot.get("variant_critical_gaps", 0),
            "by_section": by_section,
            "view": selected_view,
            "config_version": snapshot["config_version"],
            "built_at": snapshot["built_at"],
        }
        return ReadResult(
            data=data,
            metadata={
                "products_total": len(products),
                "matched_total": len(matched_products),
                "search": search,
            },
        )

    def field_authority_overview(self) -> ReadResult:
        """Return the per-field authoritative-source policy for the settings page.

        Joins the persisted authority table with the active contract's field
        names and the readiness critical set, so every field row carries its
        name, criticality, current source, source comment, and the stored view
        that source reads from. Falls back to the seed field set when no active
        release provides contract names.

        Returns:
            ``{fields: [...], sources: [SAP, LABEL]}`` under ``data``.
        """

        config = self._effective_readiness_config()
        rows = self.repository.get_field_authority()
        source_overrides, comment_overrides = _authority_maps(rows)
        active = self.repository.get_release(as_of=None)
        contracts = (
            self.repository.get_contracts(active["contract_hash"]) if active else []
        )
        critical_ids = config.model_field_ids | config.variant_field_ids

        entries: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _add(field_id: Any, name: Any) -> None:
            normalized = field_authority.normalize_field_id(field_id)
            if not normalized or normalized in seen:
                return
            seen.add(normalized)
            source, comment = _field_source_comment(
                normalized, source_overrides, comment_overrides
            )
            if normalized in config.model_field_ids:
                criticality = field_criticality.MODEL
            elif normalized in config.variant_field_ids:
                criticality = field_criticality.VARIANT
            else:
                criticality = field_criticality.NONE
            entries.append(
                {
                    "field_id": normalized,
                    "name": name,
                    "source": source,
                    "comment": comment,
                    "critical": normalized in critical_ids,
                    "criticality": criticality,
                    "empty_not_applicable": (
                        normalized in config.not_applicable_field_ids
                    ),
                    "authoritative_view": field_authority.authoritative_view(source),
                }
            )

        for contract in contracts:
            _add(
                contract.get("field_id"),
                contract.get("field_name") or contract.get("name"),
            )
        # Include any seeded or user-edited field absent from the contract set.
        for field_id in (*source_overrides, *field_authority.SEED):
            _add(field_id, None)

        entries.sort(key=lambda entry: entry["field_id"])
        return ReadResult(
            data={
                "fields": entries,
                "sources": list(field_authority.VALID_SOURCES),
                "criticality_levels": list(field_criticality.VALID_LEVELS),
            },
            metadata={"count": len(entries)},
        )

    def known_field_ids(self) -> set[str]:
        """Return the field ids a settings edit may name.

        The ids of the active release's contract plus the seeded field set
        (the same rows the Field Sources page lists); only the seed set when
        no release is active yet.

        Returns:
            Upper-case field ids.
        """

        active = self.repository.get_release(as_of=None)
        contracts = (
            self.repository.get_contracts(active["contract_hash"]) if active else []
        )
        ids = {
            field_authority.normalize_field_id(contract.get("field_id"))
            for contract in contracts
            if contract.get("field_id")
        }
        return ids | {field_authority.normalize_field_id(item) for item in field_authority.SEED}

    def validated_field_edits(self, edits: Mapping[str, Any]) -> dict[str, Any]:
        """Check a settings edit batch before anything is written.

        Every id must have the ``F`` + three digits shape and be a known field
        (:meth:`known_field_ids`), and a batch holds at most
        ``MAX_FIELD_EDITS`` entries (findings #29 and #30: fictitious critical
        ids and unbounded batches).

        Args:
            edits: field_id -> new value, as sent by the caller.

        Returns:
            The edits keyed by normalized (upper-case) field id.

        Raises:
            ValueError: Empty, too large, malformed or unknown ids.
        """

        if not edits:
            raise ValueError("At least one field edit is required")
        if len(edits) > MAX_FIELD_EDITS:
            raise ValueError(f"At most {MAX_FIELD_EDITS} field edits are allowed per request")
        known = self.known_field_ids()
        normalized: dict[str, Any] = {}
        for field_id, value in edits.items():
            fid = field_authority.normalize_field_id(field_id)
            if not _FIELD_ID_RE.fullmatch(fid):
                raise ValueError(f"Invalid field id: {str(field_id)[:16]!r}")
            if fid not in known:
                raise ValueError(f"Unknown field id: {fid}")
            normalized[fid] = value
        return normalized

    def set_field_authority(
        self, edits: Mapping[str, str], updated_by: str | None = None
    ) -> ReadResult:
        """Persist authoritative-source edits and invalidate cached snapshots.

        Args:
            edits: field_id -> source (``SAP``/``LABEL``). Validated by the
                repository; an invalid value raises before any row is written.
            updated_by: User id of the editor, stored for audit attribution.

        Returns:
            ``{updated: n}`` under ``data``.

        Raises:
            ValueError: If ``edits`` is empty or contains a bad field/source.
        """

        edits = self.validated_field_edits(edits)
        updated = self.repository.set_field_authority(edits, updated_by=updated_by)
        # The authoritative portfolio snapshot depends on this policy; drop all
        # cached views so the next read reflects the change.
        self.clear_portfolio_cache()
        return ReadResult(data={"updated": updated}, metadata={"updated": updated})

    def set_field_criticality(
        self, edits: Mapping[str, str], updated_by: str | None = None
    ) -> ReadResult:
        """Persist criticality edits and invalidate the cached readiness policy.

        Args:
            edits: field_id -> level (``NONE``/``MODEL``/``VARIANT``). Validated
                by the repository; an invalid value raises before any write.
            updated_by: User id of the editor, stored for audit attribution.

        Returns:
            ``{updated: n}`` under ``data``.

        Raises:
            ValueError: If ``edits`` is empty or contains a bad field/level.
        """

        edits = self.validated_field_edits(edits)
        updated = self.repository.set_field_criticality(edits, updated_by=updated_by)
        # Criticality drives readiness at product and portfolio grain: drop the
        # cached effective policy and every portfolio snapshot.
        self.clear_field_policy_cache()
        return ReadResult(data={"updated": updated}, metadata={"updated": updated})

    def set_field_not_applicable(
        self, edits: Mapping[str, bool], updated_by: str | None = None
    ) -> ReadResult:
        """Persist "empty is not applicable" edits and invalidate cached policy.

        Args:
            edits: field_id -> flag. ``True`` reports an empty value as
                ``NOT_APPLICABLE`` instead of a gap. Validated by the
                repository before any write.
            updated_by: User id of the editor, stored for audit attribution.

        Returns:
            ``{updated: n}`` under ``data``.

        Raises:
            ValueError: If ``edits`` is empty or contains a bad field/flag.
        """

        edits = self.validated_field_edits(edits)
        updated = self.repository.set_field_not_applicable(
            edits, updated_by=updated_by
        )
        # The flag changes gap counts at product and portfolio grain, exactly
        # like a criticality edit.
        self.clear_field_policy_cache()
        return ReadResult(data={"updated": updated}, metadata={"updated": updated})

    def quality_reports_for_model(self, *, model_id: str) -> ReadResult:
        """Return active quality-report summaries linked to one product model.

        The fixed query selects reports through ``Sample -> represents`` only;
        observation rows are never multiplied by product links.

        Args:
            model_id: Exact 13-digit product-model identifier.

        Returns:
            Stable report summaries and the guard-approved query audit.
        """

        model = _validate_model_id(model_id)
        product_iri = str(resource_iri("product-model", model))
        query = f"""
PREFIX dpp: <urn:dpp:kg:>
SELECT DISTINCT ?reportNumber ?reportDate ?totalAssessment
  ?materialId ?purchaseOrderId ?articleNumber
WHERE {{
  ?report a dpp:QualityReport ;
          dpp:reportNumber ?reportNumber ;
          dpp:hasSample ?sample .
  ?sample dpp:represents <{product_iri}> .
  OPTIONAL {{ ?report dpp:reportDate ?reportDate }}
  OPTIONAL {{ ?report dpp:totalAssessment ?totalAssessment }}
  OPTIONAL {{ ?sample dpp:materialId ?materialId }}
  OPTIONAL {{ ?sample dpp:purchaseOrderId ?purchaseOrderId }}
  OPTIONAL {{ ?sample dpp:articleNumber ?articleNumber }}
}}
ORDER BY DESC(?reportDate) STR(?reportNumber)
LIMIT 100
"""
        rows, guarded = self._select(query)
        summaries: list[dict[str, Any]] = []
        queries = [guarded]
        for row in rows:
            report_number = str(row.get("reportNumber") or "").strip()
            if not report_number:
                continue
            overview = self.quality_report(report_number=report_number)
            summaries.append(overview.data)
            queries.extend(overview.queries)
        data = {"model_id": model, "quality_reports": summaries}
        evidence = [
            _overview_evidence(item) for item in summaries
        ]
        return ReadResult(
            data=data,
            evidence=evidence,
            queries=tuple(queries),
            metadata={"model_id": model, "report_count": len(summaries)},
        )

    def quality_report(self, *, report_number: str) -> ReadResult:
        """Return one active report overview with distinct coverage counts.

        Args:
            report_number: Printed laboratory report number.

        Returns:
            Report metadata, sample details, verdicts, and kind/family counts.

        Raises:
            KeyError: If the report has no rows in the pinned active graph scope.
        """

        number = _validate_report_number(report_number)
        report_iri = str(quality_resource_iri("quality-report", number))
        header_query = f"""
PREFIX dpp: <urn:dpp:kg:>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?reportNumber ?reportDate ?orderDate ?testingStartDate ?testingEndDate
  ?aimOfTest ?totalAssessment ?physicalTestsVerdict ?fibreCompositionVerdict
  ?chemicalTestsVerdict ?gotsVerdict ?materialId ?purchaseOrderId
  ?articleNumber ?colourId ?sampleBrand ?season ?productGroup ?supplierName
  ?sampleDescription ?typeOfTest ?declaredFibreComposition
  ?determinedComposition ?fibreCompositionVerdictValue ?labLabel ?labLocation
WHERE {{
  VALUES ?report {{ <{report_iri}> }}
  ?report a dpp:QualityReport ; dpp:reportNumber ?reportNumber .
  OPTIONAL {{ ?report dpp:reportDate ?reportDate }}
  OPTIONAL {{ ?report dpp:orderDate ?orderDate }}
  OPTIONAL {{ ?report dpp:testingStartDate ?testingStartDate }}
  OPTIONAL {{ ?report dpp:testingEndDate ?testingEndDate }}
  OPTIONAL {{ ?report dpp:aimOfTest ?aimOfTest }}
  OPTIONAL {{ ?report dpp:totalAssessment ?totalAssessment }}
  OPTIONAL {{ ?report dpp:physicalTestsVerdict ?physicalTestsVerdict }}
  OPTIONAL {{ ?report dpp:fibreCompositionVerdict ?fibreCompositionVerdict }}
  OPTIONAL {{ ?report dpp:chemicalTestsVerdict ?chemicalTestsVerdict }}
  OPTIONAL {{ ?report dpp:gotsVerdict ?gotsVerdict }}
  OPTIONAL {{
    ?report dpp:performedByLab ?lab .
    OPTIONAL {{ ?lab rdfs:label ?labLabel }}
    OPTIONAL {{ ?lab dpp:labLocation ?labLocation }}
  }}
  OPTIONAL {{
    ?report dpp:hasSample ?sample .
    OPTIONAL {{ ?sample dpp:materialId ?materialId }}
    OPTIONAL {{ ?sample dpp:purchaseOrderId ?purchaseOrderId }}
    OPTIONAL {{ ?sample dpp:articleNumber ?articleNumber }}
    OPTIONAL {{ ?sample dpp:colourId ?colourId }}
    OPTIONAL {{ ?sample dpp:sampleBrand ?sampleBrand }}
    OPTIONAL {{ ?sample dpp:season ?season }}
    OPTIONAL {{ ?sample dpp:productGroup ?productGroup }}
    OPTIONAL {{ ?sample dpp:supplierName ?supplierName }}
    OPTIONAL {{ ?sample dpp:sampleDescription ?sampleDescription }}
    OPTIONAL {{ ?sample dpp:typeOfTest ?typeOfTest }}
    OPTIONAL {{ ?sample dpp:declaredFibreComposition ?declaredFibreComposition }}
    OPTIONAL {{ ?sample dpp:determinedComposition ?determinedComposition }}
    OPTIONAL {{
      ?sample dpp:fibreCompositionVerdictValue ?fibreCompositionVerdictValue
    }}
  }}
}}
ORDER BY STR(?materialId)
LIMIT 100
"""
        count_query = f"""
PREFIX dpp: <urn:dpp:kg:>
SELECT ?kind ?family (COUNT(DISTINCT ?observation) AS ?observationCount)
WHERE {{
  VALUES ?report {{ <{report_iri}> }}
  ?observation a dpp:QualityObservation ; dpp:observationOf ?report .
  OPTIONAL {{ ?observation dpp:observationKind ?kind }}
  OPTIONAL {{ ?observation dpp:testFamily ?family }}
}}
GROUP BY ?kind ?family
ORDER BY LCASE(STR(?kind)) LCASE(STR(?family))
LIMIT 100
"""
        header_rows, guarded_header = self._select(header_query)
        if not header_rows:
            raise KeyError(number)
        count_rows, guarded_counts = self._select(count_query)
        first = header_rows[0]
        samples = _unique_rows(
            {
                key: row.get(key)
                for key in (
                    "materialId",
                    "purchaseOrderId",
                    "articleNumber",
                    "colourId",
                    "sampleBrand",
                    "season",
                    "productGroup",
                    "supplierName",
                    "sampleDescription",
                    "typeOfTest",
                    "declaredFibreComposition",
                    "determinedComposition",
                    "fibreCompositionVerdictValue",
                )
                if row.get(key) is not None
            }
            for row in header_rows
        )
        coverage = [
            {
                "kind": row.get("kind"),
                "family": row.get("family"),
                "count": int(row.get("observationCount") or 0),
            }
            for row in count_rows
        ]
        total = sum(item["count"] for item in coverage)
        data = {
            "report_number": first.get("reportNumber") or number,
            "report_date": first.get("reportDate"),
            "order_date": first.get("orderDate"),
            "testing_start_date": first.get("testingStartDate"),
            "testing_end_date": first.get("testingEndDate"),
            "aim_of_test": first.get("aimOfTest"),
            "verdicts": {
                "total": first.get("totalAssessment"),
                "physical": first.get("physicalTestsVerdict"),
                "fibre_composition": first.get("fibreCompositionVerdict"),
                "chemical": first.get("chemicalTestsVerdict"),
                "gots": first.get("gotsVerdict"),
            },
            "laboratory": {
                "name": first.get("labLabel"),
                "location": first.get("labLocation"),
            },
            "samples": samples,
            "observation_total": total,
            "coverage": coverage,
        }
        return ReadResult(
            data=data,
            evidence=[_overview_evidence(data), *coverage],
            queries=(guarded_header, guarded_counts),
            metadata={
                "report_number": number,
                "observation_total": total,
                "coverage_group_count": len(coverage),
            },
        )

    def quality_observations(
        self,
        *,
        report_number: str,
        kind: str | None = None,
        family: str | None = None,
        test_type: str | None = None,
        offset: int = 0,
        limit: int = _DEFAULT_PAGE_LIMIT,
    ) -> ReadResult:
        """Return one deterministic, report-grain observation page.

        Args:
            report_number: Printed report number.
            kind: Optional case-insensitive exact observation-kind filter.
            family: Optional case-insensitive exact test-family filter.
            test_type: Optional case-insensitive exact test-type filter.
            offset: Zero-based result offset.
            limit: Page size from 1 through 100 (default 50).

        Returns:
            Page with independent distinct total, stable order, and ``has_more``.
        """

        number = _validate_report_number(report_number)
        page_offset, page_limit = _validate_page(offset, limit)
        filters = {
            "kind": _validate_filter("kind", kind),
            "family": _validate_filter("family", family),
            "test_type": _validate_filter("test_type", test_type),
        }
        if filters["kind"] and filters["kind"].casefold() not in _OBSERVATION_KINDS:
            raise ValueError(
                "Observation kind must be chemical, colour_fastness, or physical"
            )
        report_iri = str(quality_resource_iri("quality-report", number))
        filter_clause = _observation_filter_clause(filters)
        count_query = f"""
PREFIX dpp: <urn:dpp:kg:>
SELECT (COUNT(DISTINCT ?observation) AS ?total)
WHERE {{
  VALUES ?report {{ <{report_iri}> }}
  ?observation a dpp:QualityObservation ; dpp:observationOf ?report .
  OPTIONAL {{ ?observation dpp:observationKind ?kind }}
  OPTIONAL {{ ?observation dpp:testFamily ?family }}
  OPTIONAL {{ ?observation dpp:testType ?testType }}
  {filter_clause}
}}
"""
        page_query = f"""
PREFIX dpp: <urn:dpp:kg:>
SELECT ?observation ?kind ?family ?testType ?substance ?adjacentFibre
  ?attribute ?direction ?interval ?fibreName ?rawValue ?qualifier
  ?reportingLimit ?unit ?verdict ?componentRef ?componentCode
  ?componentDescription ?methodText ?methodStandardCode
WHERE {{
  VALUES ?report {{ <{report_iri}> }}
  ?observation a dpp:QualityObservation ; dpp:observationOf ?report .
  OPTIONAL {{ ?observation dpp:observationKind ?kind }}
  OPTIONAL {{ ?observation dpp:testFamily ?family }}
  OPTIONAL {{ ?observation dpp:testType ?testType }}
  OPTIONAL {{ ?observation dpp:substance ?substance }}
  OPTIONAL {{ ?observation dpp:adjacentFibre ?adjacentFibre }}
  OPTIONAL {{ ?observation dpp:attribute ?attribute }}
  OPTIONAL {{ ?observation dpp:direction ?direction }}
  OPTIONAL {{ ?observation dpp:interval ?interval }}
  OPTIONAL {{ ?observation dpp:fibreName ?fibreName }}
  OPTIONAL {{ ?observation dpp:rawValue ?rawValue }}
  OPTIONAL {{ ?observation dpp:qualifier ?qualifier }}
  OPTIONAL {{ ?observation dpp:reportingLimit ?reportingLimit }}
  OPTIONAL {{ ?observation dpp:unit ?unit }}
  OPTIONAL {{ ?observation dpp:verdict ?verdict }}
  OPTIONAL {{ ?observation dpp:componentRef ?componentRef }}
  OPTIONAL {{
    ?observation dpp:observedComponent ?component .
    OPTIONAL {{ ?component dpp:componentCode ?componentCode }}
    OPTIONAL {{ ?component dpp:componentDescription ?componentDescription }}
  }}
  OPTIONAL {{
    ?observation dpp:usesMethod ?method .
    OPTIONAL {{ ?method dpp:methodText ?methodText }}
    OPTIONAL {{ ?method dpp:methodStandardCode ?methodStandardCode }}
  }}
  {filter_clause}
}}
ORDER BY STR(?observation)
LIMIT {page_limit}
OFFSET {page_offset}
"""
        count_rows, guarded_count = self._select(count_query)
        total = int(count_rows[0].get("total") or 0) if count_rows else 0
        rows, guarded_page = self._select(page_query)
        observations = [_normalize_observation(row) for row in rows]
        data = {
            "report_number": number,
            "filters": {key: value for key, value in filters.items() if value},
            "observations": observations,
            "total": total,
            "offset": page_offset,
            "limit": page_limit,
            "has_more": page_offset + len(observations) < total,
        }
        return ReadResult(
            data=data,
            evidence=observations,
            queries=(guarded_count, guarded_page),
            metadata={
                "report_number": number,
                "filters": data["filters"],
                "total": total,
                "offset": page_offset,
                "limit": page_limit,
                "returned": len(observations),
                "has_more": data["has_more"],
            },
        )

    def _select(self, query: str) -> tuple[list[dict[str, Any]], str]:
        """Guard and execute one fixed SELECT against the active graph scope."""

        active = self.repository.get_active_release()
        if active is None:
            raise LookupError("No active knowledge-graph release")
        active_graphs = self.backend.active_graph_scope(active)
        guarded = guard_select_query(
            query,
            active_graphs=active_graphs,
            allowed_graphs=set(active_graphs),
            max_limit=self.settings.sparql_row_limit,
        )
        rows = self.repository.sparql_select(guarded)
        return (rows if isinstance(rows, list) else []), guarded


def _readiness_identity(
    dpp: Mapping[str, Any], config: Any
) -> dict[str, Any]:
    """Return the configured product identity values from one projection."""

    brand_details = _field_details(dpp, config.brand_field_id)
    return {
        "name": readiness_field_value(dpp, config.name_field_id),
        "brand": readiness_field_value(dpp, config.brand_field_id),
        "division": (
            brand_details.get("division")
            if isinstance(brand_details, Mapping)
            else None
        ),
        "supplier": readiness_field_value(dpp, config.supplier_field_id),
        "category": readiness_field_value(dpp, config.category_field_id),
    }


def _field_details(dpp: Mapping[str, Any], field_id: str | None) -> Any:
    """Return structured details for one configured identity field."""

    if not field_id:
        return None
    target = field_id.strip().upper()
    for field in dpp.get("fields", []) or []:
        if str(field.get("field_id", "")).strip().upper() == target:
            return field.get("details")
    return None


def _overall_summary(result: Any) -> dict[str, Any]:
    """Return public critical-checklist totals for one computed view."""

    return {
        "is_ready": result.is_ready,
        "critical_present": result.critical_present,
        "critical_total": result.critical_total,
        "critical_gaps": result.critical_gaps,
        "non_critical_gaps": result.non_critical_gaps,
    }


def _section_summary(section: Mapping[str, Any]) -> dict[str, Any]:
    """Return public critical-checklist totals for one section and view."""

    present = int(section.get("critical_present", 0))
    total = int(section.get("critical_total", 0))
    return {
        "is_ready": total == 0 or present == total,
        "critical_present": present,
        "critical_total": total,
        "critical_gaps": total - present,
        "non_critical_gaps": int(section.get("non_critical_gaps", 0)),
    }


# Source views compared field by field, with the status used when only that
# source has a value. "differences" is a stored audit view, not a source.
_COMPARED_SOURCE_VIEWS = (
    ("current", "CURRENT_ONLY"),
    ("printed_label", "PRINTED_ONLY"),
    (QUALITY_VIEW, "QUALITY_ONLY"),
)


def _comparison_status(evidence: Mapping[str, Mapping[str, Any]]) -> str:
    """Classify S/4, label-supplier and quality-report evidence without averaging.

    Args:
        evidence: The field's projection per view; sources absent from the
            mapping count as MISSING.

    Returns:
        ``MATCH`` when every available source agrees, ``CONFLICT`` when any two
        disagree, ``<SOURCE>_ONLY`` when exactly one source has a value, else
        ``NOT_APPLICABLE`` / ``CANDIDATE`` / ``REJECTED`` / ``MISSING``.
    """

    statuses = {
        view: str((evidence.get(view) or {}).get("value_status") or "MISSING").upper()
        for view, _ in _COMPARED_SOURCE_VIEWS
    }
    available = [view for view, status in statuses.items() if status == "AVAILABLE"]
    if len(available) >= 2:
        values = {
            _canonical_public_value(evidence[view].get("value")) for view in available
        }
        return "MATCH" if len(values) == 1 else "CONFLICT"
    if not available and (
        statuses["current"] == statuses["printed_label"] == NOT_APPLICABLE_STATUS
    ):
        return NOT_APPLICABLE_STATUS
    if available:
        return dict(_COMPARED_SOURCE_VIEWS)[available[0]]
    if "CANDIDATE" in statuses.values():
        return "CANDIDATE"
    if "REJECTED" in statuses.values():
        return "REJECTED"
    return "MISSING"


def _available_at_variants(
    variant_ids: Sequence[str],
    variant_labels: Mapping[str, Mapping[str, Any]],
    *,
    selected_variant: str | None,
) -> list[dict[str, str | None]]:
    """Format sibling field availability without exposing or copying values.

    Args:
        variant_ids: Variants with an active approved field value.
        variant_labels: Existing size/EAN metadata keyed by variant ID.
        selected_variant: Variant currently displayed, if any.

    Returns:
        Stable variant IDs and their optional size labels, excluding the
        selected variant because a missing selected value cannot be its source.
    """

    return [
        {
            "variant_id": variant_id,
            "size": variant_labels.get(variant_id, {}).get("size"),
        }
        for variant_id in variant_ids
        if variant_id != selected_variant
    ]


def _canonical_public_value(value: Any) -> str:
    """Return deterministic JSON for comparing projected public values."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _validate_product_identifier(identifier: str) -> str:
    """Return one normalized product identifier or raise a public-safe error."""

    value = str(identifier or "").strip()
    if not value.isdigit() or len(value) not in _PRODUCT_LENGTHS:
        raise ValueError("Product identifier must contain exactly 8, 13, or 16 digits")
    return value


def _validate_model_id(model_id: str) -> str:
    """Validate and return one exact 13-digit product-model identifier."""

    value = _validate_product_identifier(model_id)
    if len(value) != 13:
        raise ValueError("Model identifier must contain exactly 13 digits")
    return value


def _validate_variant_id(variant_id: str) -> str:
    """Validate and return one exact 16-digit product-variant identifier."""

    value = _validate_product_identifier(variant_id)
    if len(value) != 16:
        raise ValueError("Variant identifier must contain exactly 16 digits")
    return value


def _validate_variant_of(model_id: str, variant_id: str) -> str:
    """Validate a 16-digit variant id that belongs to the 13-digit model.

    A variant's first 13 digits are its model id; a variant of another model
    would mix that product's data into this one (finding #7).

    Args:
        model_id: Validated 13-digit model id.
        variant_id: Requested variant id.

    Returns:
        The validated variant id.

    Raises:
        ValueError: Wrong shape, or the variant belongs to another model.
    """

    value = _validate_variant_id(variant_id)
    if not value.startswith(model_id):
        raise ValueError("Variant identifier does not belong to the requested model")
    return value


def _validate_view(view: str) -> str:
    """Return one supported evidence view.

    Accepts the three stored views plus the synthetic ``authoritative`` view.
    ``authoritative`` is only ever built by merging the two source views at read
    time; it must never be forwarded to a backend projection call.
    """

    value = str(view or "").strip()
    if value not in {
        "current",
        "printed_label",
        "differences",
        AUTHORITATIVE_VIEW,
    }:
        raise ValueError("Unsupported evidence view")
    return value


def _validate_field_id(field_id: str) -> str:
    """Return one normalized F identifier or raise a public-safe error."""

    value = str(field_id or "").strip().upper()
    if not _FIELD_ID_RE.fullmatch(value):
        raise ValueError("Field identifier must use the FXXX format")
    return value


def _validate_field_requests(fields: Sequence[str]) -> list[str]:
    """Validate a bounded list of field IDs or business-name search terms."""

    requested = list(dict.fromkeys(str(item).strip() for item in fields if str(item).strip()))
    if not requested:
        raise ValueError("At least one field identifier or name is required")
    if len(requested) > 20:
        raise ValueError("At most 20 fields may be requested at once")
    if any(len(item) > 120 for item in requested):
        raise ValueError("Field names must not exceed 120 characters")
    return requested


def _normalize_name(value: str) -> str:
    """Normalize a business field name for deterministic matching."""

    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def _resolve_field_requests(
    requested: Sequence[str], available: Sequence[Mapping[str, Any]]
) -> tuple[list[str], list[str]]:
    """Resolve IDs or names against the response's authoritative field catalog."""

    by_id = {str(item.get("field_id")): item for item in available}
    names = [
        (str(item.get("field_id")), _normalize_name(str(item.get("name") or "")))
        for item in available
    ]
    resolved: list[str] = []
    unresolved: list[str] = []
    for request in requested:
        upper = request.upper()
        if _FIELD_ID_RE.fullmatch(upper):
            matches = [upper] if upper in by_id else []
        else:
            needle = _normalize_name(request)
            aliases = _FIELD_REQUEST_ALIASES.get(needle, ())
            exact = [field_id for field_id, name in names if name == needle]
            matches = list(aliases) or exact or [
                field_id
                for field_id, name in names
                if needle and all(token in name.split() for token in needle.split())
            ]
        if not matches:
            unresolved.append(request)
            continue
        for field_id in matches:
            if field_id not in resolved:
                resolved.append(field_id)
    return resolved, unresolved


def _validate_report_number(report_number: str) -> str:
    """Validate a bounded report number before minting its quality IRI."""

    value = str(report_number or "").strip()
    if not _REPORT_NUMBER_RE.fullmatch(value):
        raise ValueError("Report number contains unsupported characters")
    return value


def _validate_filter(name: str, value: str | None) -> str | None:
    """Validate one optional observation filter without embedding raw SPARQL."""

    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    if len(normalized) > 120:
        raise ValueError(f"Observation {name} filter must not exceed 120 characters")
    return normalized


def _validate_page(offset: int, limit: int) -> tuple[int, int]:
    """Validate deterministic page bounds and return integer values."""

    page_offset = int(offset)
    page_limit = int(limit)
    if page_offset < 0:
        raise ValueError("Observation offset must be zero or greater")
    if page_limit < 1 or page_limit > _MAX_PAGE_LIMIT:
        raise ValueError("Observation limit must be between 1 and 100")
    return page_offset, page_limit


def _observation_filter_clause(filters: Mapping[str, str | None]) -> str:
    """Build fixed case-insensitive filters using RDFLib-escaped literals."""

    variables = {"kind": "kind", "family": "family", "test_type": "testType"}
    clauses = []
    for key, value in filters.items():
        if value:
            literal = Literal(value.lower()).n3()
            clauses.append(f"FILTER(LCASE(STR(?{variables[key]})) = {literal})")
    return "\n  ".join(clauses)


def _field_sources(fields: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return unique public provenance descriptors from selected DPP fields."""

    rows = (
        {
            key: value
            for key, value in item.items()
            if key in {"source_snapshot_id", "source_record_id", "source_kind", "locator"}
            and value is not None
        }
        for field in fields
        for item in field.get("provenance", [])
    )
    return _unique_rows(rows)


def _filter_portfolio_products(
    products: Sequence[Mapping[str, Any]], search: str | None
) -> list[dict[str, Any]]:
    """Return product summaries matching a case-insensitive catalog term.

    The portfolio snapshot remains the single source for aggregate readiness,
    while this filter ensures API pages and export suggestions search every
    published model before their caller applies an offset and limit.
    """

    term = str(search or "").strip().casefold()
    if not term:
        return [dict(product) for product in products]
    fields = ("model_id", "name", "supplier", "category")
    return [
        dict(product)
        for product in products
        if term in " ".join(
            _portfolio_search_text(product.get(field)) for field in fields
        ).casefold()
    ]


def _portfolio_search_text(value: Any) -> str:
    """Return scalar or structured summary values as safe searchable text."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _portfolio_projection(
    *,
    model_id: str,
    view: str,
    version: Mapping[str, Any],
    contracts: Sequence[Mapping[str, Any]],
    field_inputs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the minimal DPP shape consumed by readiness scoring.

    Args:
        model_id: Product model represented by the immutable DPP version.
        view: Evidence view applied to the bulk field inputs.
        version: Latest DPP publication metadata for the model.
        contracts: Shared contract definitions for the version's contract hash.
        field_inputs: Bulk approved values and candidate governance by field ID.

    Returns:
        DPP-compatible metadata and fields without provenance or raw evidence.
    """

    metadata_values = {
        "F001": version.get("dpp_uuid"),
        "F002": version.get("version"),
        "F003": version.get("issued_at"),
        "F004": version.get("updated_at"),
    }
    fields: list[dict[str, Any]] = []
    for contract in contracts:
        field_id = str(contract.get("field_id"))
        item = field_inputs.get(field_id, {})
        assertions = item.get("assertions", []) or []
        field = {
            "field_id": field_id,
            "name": contract.get("field_name") or contract.get("name") or field_id,
            "unit": contract.get("unit"),
            "poc_disposition": contract.get("poc_disposition"),
            "obligation": contract.get("obligation"),
            "raw_contract": contract.get("raw_contract", {}),
        }
        if field_id in metadata_values:
            field.update(
                value=metadata_values[field_id],
                governance_status="APPROVED",
                value_status="AVAILABLE",
            )
        elif assertions:
            value, details, conflict = project_assertion_values(
                field_id,
                assertions,
                contract.get("cardinality"),
            )
            field.update(
                value=value,
                details=details,
                governance_status=(
                    item.get("revision_governance_status") or "APPROVED"
                ),
                value_status=(
                    "CONFLICT"
                    if conflict
                    else "AVAILABLE"
                    if value is not None
                    else "CANDIDATE"
                ),
            )
        else:
            candidate_statuses = item.get("candidate_governance_statuses", []) or []
            governance = (
                "REJECTED"
                if candidate_statuses
                and all(status == "REJECTED" for status in candidate_statuses)
                else "CANDIDATE"
            )
            field.update(
                value=None,
                governance_status=governance,
                value_status=governance if candidate_statuses else "MISSING",
            )
        fields.append(field)
    return {
        "model_id": model_id,
        "variant_id": None,
        "view": view,
        "dpp_uuid": version.get("dpp_uuid"),
        "version": version.get("version"),
        "contract_hash": version.get("contract_hash"),
        "issued_at": version.get("issued_at"),
        "updated_at": version.get("updated_at"),
        "fields": fields,
    }


def _authority_maps(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, str | None]]:
    """Split persisted authority rows into source and comment override maps.

    Args:
        rows: ``get_field_authority`` output (field_id/source/comment dicts).

    Returns:
        ``(source_overrides, comment_overrides)`` keyed by upper-case field id.
    """

    source_overrides: dict[str, str] = {}
    comment_overrides: dict[str, str | None] = {}
    for row in rows:
        field_id = field_authority.normalize_field_id(row.get("field_id"))
        if not field_id:
            continue
        source = row.get("source")
        if source:
            source_overrides[field_id] = str(source)
        comment_overrides[field_id] = row.get("comment")
    return source_overrides, comment_overrides


def _field_source_comment(
    field_id: str,
    source_overrides: Mapping[str, str],
    comment_overrides: Mapping[str, str | None],
) -> tuple[str, str | None]:
    """Return the authoritative source and comment for one field.

    Live table overrides win over the immutable seed; a comment falls back to
    the seed comment when the table row carries none.
    """

    normalized = field_authority.normalize_field_id(field_id)
    source = field_authority.resolve_source(normalized, source_overrides)
    comment = comment_overrides.get(normalized)
    if comment is None:
        seeded = field_authority.SEED.get(normalized)
        comment = seeded[1] if seeded else None
    return source, comment


def _is_available(field: Mapping[str, Any] | None) -> bool:
    """Return whether a projected field carries a publishable value."""

    return str((field or {}).get("value_status") or "MISSING").upper() == "AVAILABLE"


def _authoritative_field(
    fields_by_view: Mapping[str, Mapping[str, Any]],
    source: str,
    comment: str | None,
) -> dict[str, Any]:
    """Merge one field's source projections into its authoritative value.

    The authoritative source's value is used when available; otherwise the
    remaining sources are tried in the fixed fallback order (SAP, LABEL,
    QUALITY; client email rule) and ``resolved_source`` records which source
    actually supplied the published value.

    Args:
        fields_by_view: The field's projection per source view
            (``current``, ``printed_label``, ``quality_report``). Views absent
            from the mapping are skipped.
        source: The field's authoritative source (``SAP``, ``LABEL`` or
            ``QUALITY``).
        comment: Optional source comment to surface (e.g. ``Test Report``).

    Returns:
        The chosen field dict augmented with ``authoritative_source``,
        ``resolved_source``, and (when present) ``source_comment``. When no
        source has a value, the authoritative source's (empty) field is kept.
    """

    order = field_authority.fallback_order(source)
    primary_source = order[0]
    # Default when nothing is available anywhere: stay on the authoritative
    # source's (empty) field, or any present view if that one is absent.
    resolved_source = primary_source
    chosen = fields_by_view.get(field_authority.authoritative_view(primary_source))
    if chosen is None:
        chosen = next(iter(fields_by_view.values()), {})
    for candidate in order:
        field = fields_by_view.get(field_authority.authoritative_view(candidate))
        if _is_available(field):
            resolved_source, chosen = candidate, field
            break

    merged = dict(chosen)
    merged["authoritative_source"] = primary_source
    merged["resolved_source"] = resolved_source
    if comment:
        merged["source_comment"] = comment
    return merged


def _merge_authoritative_projection(
    dpps_by_view: Mapping[str, Mapping[str, Any]],
    source_overrides: Mapping[str, str],
    comment_overrides: Mapping[str, str | None],
) -> dict[str, Any]:
    """Combine the source projections into one authoritative DPP.

    Args:
        dpps_by_view: Projections of the same subject per source view. Must
            contain ``current`` (S/4; canonical field set/order); may contain
            ``printed_label`` (LABEL) and ``quality_report`` (lab reports).
        source_overrides: Persisted field_id -> source overrides.
        comment_overrides: Persisted field_id -> comment overrides.

    Returns:
        A DPP-shaped dict identical to the ``current`` projection except
        ``view`` is ``authoritative`` and each field is the merged
        authoritative value.
    """

    current_dpp = dpps_by_view["current"]
    by_view = {
        view: {str(field.get("field_id")): field for field in dpp.get("fields", []) or []}
        for view, dpp in dpps_by_view.items()
    }
    merged_fields: list[dict[str, Any]] = []
    for current_field in current_dpp.get("fields", []) or []:
        field_id = str(current_field.get("field_id"))
        source, comment = _field_source_comment(
            field_id, source_overrides, comment_overrides
        )
        fields_by_view = {
            view: fields[field_id] for view, fields in by_view.items() if field_id in fields
        }
        merged_fields.append(_authoritative_field(fields_by_view, source, comment))
    merged = dict(current_dpp)
    merged["view"] = AUTHORITATIVE_VIEW
    merged["fields"] = merged_fields
    return merged


def _merge_variant_availability(
    parts: Any,
) -> dict[str, dict[str, Any]]:
    """Union several bulk variant-availability maps per model and field.

    Used for the authoritative view, where a variant is covered if either source
    view supplies the field. Variant enumerations and per-field available sets
    are unioned across the input maps.

    Args:
        parts: Iterable of ``get_variant_field_availability_bulk`` results.

    Returns:
        One merged ``model_id -> {"variant_ids": [...], "available": {...}}`` map.
    """

    merged: dict[str, dict[str, Any]] = {}
    for part in parts:
        for model_id, entry in (part or {}).items():
            target = merged.setdefault(
                model_id, {"variant_ids": [], "available": {}}
            )
            target["variant_ids"] = sorted(
                set(target["variant_ids"]) | set(entry.get("variant_ids", []) or [])
            )
            for field_id, variants in (entry.get("available", {}) or {}).items():
                target["available"][field_id] = sorted(
                    set(target["available"].get(field_id, []))
                    | set(variants or [])
                )
    return merged


def _export_field_key(name: Any) -> str:
    """Return one stable snake-case JSON key from a contract field name.

    Args:
        name: Workbook field name.

    Returns:
        ASCII snake-case key, for example ``DPP UUID`` -> ``dpp_uuid``.

    Raises:
        ValueError: If the field name cannot produce a non-empty key.
    """

    normalized = unicodedata.normalize("NFKD", str(name or ""))
    ascii_name = "".join(char for char in normalized if not unicodedata.combining(char))
    key = re.sub(r"[^A-Za-z0-9]+", "_", ascii_name.replace("&", " and "))
    key = key.strip("_").lower()
    if not key:
        raise ValueError("DPP export field name cannot be normalized")
    return key


def _compact_field_evidence(field: Mapping[str, Any]) -> dict[str, Any]:
    """Return a selected field without verbose candidate or provenance arrays."""

    compact = {
        key: field.get(key)
        for key in (
            "field_id",
            "name",
            "value",
            "details",
            "unit",
            "governance_status",
            "value_status",
        )
        if field.get(key) is not None
    }
    if field.get("details") in (None, {}, []) and field.get("raw_value") is not None:
        compact["raw_value"] = field["raw_value"]
    return compact


def _overview_evidence(overview: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact report-level evidence without nested observation pages."""

    return {
        "report_number": overview.get("report_number"),
        "report_date": overview.get("report_date"),
        "verdicts": overview.get("verdicts"),
        "observation_total": overview.get("observation_total"),
        "coverage": overview.get("coverage"),
    }


def _normalize_observation(row: Mapping[str, Any]) -> dict[str, Any]:
    """Map SPARQL variable names to stable snake-case observation fields."""

    names = {
        "observation": "observation_id",
        "kind": "kind",
        "family": "family",
        "testType": "test_type",
        "substance": "substance",
        "adjacentFibre": "adjacent_fibre",
        "attribute": "attribute",
        "direction": "direction",
        "interval": "interval",
        "fibreName": "fibre_name",
        "rawValue": "raw_value",
        "qualifier": "qualifier",
        "reportingLimit": "reporting_limit",
        "unit": "unit",
        "verdict": "verdict",
        "componentRef": "component_ref",
        "componentCode": "component_code",
        "componentDescription": "component_description",
        "methodText": "method_text",
        "methodStandardCode": "method_standard_code",
    }
    return {
        target: row.get(source)
        for source, target in names.items()
        if row.get(source) is not None
    }


def _unique_rows(rows: Sequence[Mapping[str, Any]] | Any) -> list[dict[str, Any]]:
    """Return stable unique mappings while preserving first-seen order."""

    result: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()
    for row in rows:
        item = dict(row)
        fingerprint = tuple(sorted((key, repr(value)) for key, value in item.items()))
        if item and fingerprint not in seen:
            seen.add(fingerprint)
            result.append(item)
    return result
