"""Application configuration for the DPP knowledge-graph backend.

Only non-secret settings live here (models, limits, IRIs, CORS origin). Every
credential (SAP HANA, SAP AI Core, XSUAA) comes from Cloud Foundry service
bindings, read by :mod:`app.integrations.service_bindings` (``VCAP_SERVICES``
on Cloud Foundry, ``vcap-local.json`` on a laptop). See docs/service-bindings.md.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from app.integrations.service_bindings import (
    BindingConfigurationError,
    get_hana_credentials,
)

API_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENT_PROCESSING_MODEL = "gpt-6.1-sol"

# Load the project-local API environment (non-secret settings such as
# AICORE_RESOURCE_GROUP, AUTH_MODE and model names) before any SAP client is
# constructed. Cloud Foundry/system variables keep precedence over this file.
load_dotenv(API_DIR / ".env", override=False)


# The HANA binding's optional "schema" must be a plain (unquoted-style)
# identifier: it is embedded in SET SCHEMA / CREATE SCHEMA statements, which
# cannot take bind parameters.
_SCHEMA_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def optional_schema_name(raw: str | None) -> str | None:
    """Validate the optional application schema of the HANA binding.

    Args:
        raw: The binding's ``schema`` value; ``None`` or blank means "no
            override".

    Returns:
        The schema name, or ``None`` to keep the login user's own schema.

    Raises:
        ValueError: If the value is not a plain identifier.
    """

    value = (raw or "").strip()
    if not value:
        return None
    if not _SCHEMA_NAME_RE.fullmatch(value):
        raise ValueError(
            "The HANA binding schema must contain only letters, digits and underscores "
            "and must not start with a digit"
        )
    return value


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings used by API, HANA, ingestion, and LLM code.

    Attributes:
        app_env: Runtime environment label.
        allowed_origin: Optional browser origin allowed by CORS.
        upload_max_bytes: Maximum combined multipart upload size.
        kg_base_iri: Base IRI for knowledge-graph resources and named graphs.
        document_processing_model: SAP Gen AI Hub model used for document extraction.
        kg_agent_provider: Optional KG-agent provider override.
        kg_agent_model: Optional KG-agent model-name override.
        kg_agent_fallback_provider: Optional KG-agent fallback-provider override.
        kg_agent_fallback_model: Optional KG-agent fallback-model-name override.
        sparql_row_limit: Maximum generated-query row count.
        sparql_batch_size: Maximum RDF N-Triples lines per insert.
        quality_report_batch_size: Maximum quality-report PDFs extracted in
            parallel; further uploads queue until a slot frees.
        export_batch_workers: Maximum products assembled in parallel during a
            batch DPP export; further products queue until a worker frees.
        sparql_timeout_seconds: Statement timeout of read-only SPARQL queries
            (assistant and readiness reads); graph loads are not limited.
        quality_pdf_max_bytes: Maximum size of one quality-report PDF upload.
    """

    app_env: str
    allowed_origin: str | None
    upload_max_bytes: int
    kg_base_iri: str
    document_processing_model: str
    sparql_row_limit: int
    sparql_batch_size: int
    quality_report_batch_size: int = 4
    export_batch_workers: int = 8
    sparql_timeout_seconds: int = 60
    quality_pdf_max_bytes: int = 15 * 1024 * 1024
    kg_agent_provider: str | None = None
    kg_agent_model: str | None = None
    kg_agent_fallback_provider: str | None = None
    kg_agent_fallback_model: str | None = None

    @property
    def hana_configured(self) -> bool:
        """Return whether a valid HANA service binding is available.

        Returns:
            True when :func:`get_hana_credentials` finds exactly one valid
            ``hana`` binding (Cloud Foundry ``VCAP_SERVICES`` or the local
            ``vcap-local.json``), False otherwise.
        """

        try:
            get_hana_credentials()
        except BindingConfigurationError:
            return False
        return True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build and cache application settings from environment variables.

    Returns:
        Immutable application settings.
    """

    upload_max_bytes = int(os.getenv("DPP_UPLOAD_MAX_BYTES", str(50 * 1024 * 1024)))
    if upload_max_bytes < 1:
        raise ValueError("DPP_UPLOAD_MAX_BYTES must be positive")
    quality_report_batch_size = int(os.getenv("QUALITY_REPORT_BATCH_SIZE", "4"))
    if quality_report_batch_size < 1:
        raise ValueError("QUALITY_REPORT_BATCH_SIZE must be positive")
    export_batch_workers = int(os.getenv("EXPORT_BATCH_WORKERS", "8"))
    if export_batch_workers < 1:
        raise ValueError("EXPORT_BATCH_WORKERS must be positive")
    sparql_timeout_seconds = int(os.getenv("KG_SPARQL_TIMEOUT_SECONDS", "60"))
    if sparql_timeout_seconds < 1:
        raise ValueError("KG_SPARQL_TIMEOUT_SECONDS must be positive")
    quality_pdf_max_bytes = int(os.getenv("QUALITY_PDF_MAX_BYTES", str(15 * 1024 * 1024)))
    if quality_pdf_max_bytes < 1:
        raise ValueError("QUALITY_PDF_MAX_BYTES must be positive")
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        allowed_origin=os.getenv("ALLOWED_ORIGIN"),
        upload_max_bytes=upload_max_bytes,
        kg_base_iri=os.getenv("KG_BASE_IRI", "urn:dpp:kg:").rstrip("/#"),
        document_processing_model=os.getenv(
            "DOCUMENT_PROCESSING_MODEL", DEFAULT_DOCUMENT_PROCESSING_MODEL
        ),
        sparql_row_limit=int(os.getenv("KG_SPARQL_ROW_LIMIT", "100")),
        sparql_batch_size=int(os.getenv("KG_SPARQL_BATCH_SIZE", "400")),
        quality_report_batch_size=quality_report_batch_size,
        export_batch_workers=export_batch_workers,
        sparql_timeout_seconds=sparql_timeout_seconds,
        quality_pdf_max_bytes=quality_pdf_max_bytes,
        kg_agent_provider=(os.getenv("KG_AGENT_PROVIDER") or "").strip()
        or None,
        kg_agent_model=(os.getenv("KG_AGENT_MODEL") or "").strip() or None,
        kg_agent_fallback_provider=(
            os.getenv("KG_AGENT_FALLBACK_PROVIDER") or ""
        ).strip()
        or None,
        kg_agent_fallback_model=(os.getenv("KG_AGENT_FALLBACK_MODEL") or "").strip()
        or None,
    )
