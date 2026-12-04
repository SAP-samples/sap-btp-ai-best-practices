"""Public HANA repository facade for the DPP backend."""

from app.kg.hana_authority import FieldAuthorityRepository
from app.kg.hana_criticality import FieldCriticalityRepository
from app.kg.hana_export import ExportJobRepository
from app.kg.hana_imports import ImportConflictError
from app.kg.hana_quality import QualityRepository
from app.kg.hana_schema import TABLE_SPECS, TableSpec, quote_identifier
from app.kg.hana_usage import UsageRepository


class HanaRepository(
    QualityRepository,
    UsageRepository,
    ExportJobRepository,
    FieldAuthorityRepository,
    FieldCriticalityRepository,
):
    """Compose import, governance, RDF, quality, export, usage, and field policy.

    ``QualityRepository`` extends ``GraphRepository`` (which chains through the
    governance and import repositories) while ``UsageRepository``,
    ``ExportJobRepository``, ``FieldAuthorityRepository`` and
    ``FieldCriticalityRepository`` extend ``ImportRepository`` directly; all
    share ``ImportRepository`` as their base, so C3 linearizes them into one
    repository exposing the full DPP pipeline, quality-report job persistence,
    batch-export job persistence, LLM usage recording/aggregation, and the
    editable per-field authoritative-source and criticality policies.
    """


__all__ = [
    "HanaRepository",
    "ImportConflictError",
    "TABLE_SPECS",
    "TableSpec",
    "quote_identifier",
]
