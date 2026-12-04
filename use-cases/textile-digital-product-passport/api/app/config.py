"""Application configuration for the DPP knowledge-graph backend."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

API_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENT_PROCESSING_MODEL = "gpt-6.1-sol"

# Load the project-local API environment before any SAP client is constructed.
# Cloud Foundry/system variables keep precedence over values from this file.
load_dotenv(API_DIR / ".env", override=False)


# A HANA_SCHEMA value must be a plain (unquoted-style) identifier: it is embedded in
# SET SCHEMA / CREATE SCHEMA statements, which cannot take bind parameters.
_SCHEMA_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _optional_schema(raw: str | None) -> str | None:
    """Validate the optional HANA_SCHEMA override.

    Args:
        raw: Raw environment value; ``None`` or blank means "no override".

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
            "HANA_SCHEMA must contain only letters, digits and underscores "
            "and must not start with a digit"
        )
    return value


def _env_bool(name: str, default: bool) -> bool:
    """Return an environment variable parsed as a boolean.

    Args:
        name: Environment-variable name.
        default: Value used when the variable is absent.

    Returns:
        Parsed boolean value.
    """

    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings used by API, HANA, ingestion, and LLM code.

    Attributes:
        app_env: Runtime environment label.
        api_key: Shared API key protecting internal POC endpoints.
        allowed_origin: Optional browser origin allowed by CORS.
        hana_address: SAP HANA host.
        hana_port: SAP HANA port.
        hana_user: SAP HANA technical user.
        hana_password: SAP HANA technical-user password.
        hana_encrypt: Whether the HANA connection uses encryption.
        hana_schema: Optional schema the application works in. ``None`` keeps
            the login user's own schema; otherwise the schema is created when
            missing and selected on every connection.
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
    """

    app_env: str
    api_key: str | None
    allowed_origin: str | None
    hana_address: str | None
    hana_port: int
    hana_user: str | None
    hana_password: str | None
    hana_encrypt: bool
    upload_max_bytes: int
    kg_base_iri: str
    document_processing_model: str
    sparql_row_limit: int
    sparql_batch_size: int
    quality_report_batch_size: int = 4
    export_batch_workers: int = 8
    kg_agent_provider: str | None = None
    kg_agent_model: str | None = None
    kg_agent_fallback_provider: str | None = None
    kg_agent_fallback_model: str | None = None
    hana_schema: str | None = None

    @property
    def hana_configured(self) -> bool:
        """Return whether all required HANA credentials are configured."""

        return all(
            (
                self.hana_address,
                self.hana_port,
                self.hana_user,
                self.hana_password,
            )
        )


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
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        api_key=os.getenv("API_KEY"),
        allowed_origin=os.getenv("ALLOWED_ORIGIN"),
        hana_address=os.getenv("HANA_ADDRESS"),
        hana_port=int(os.getenv("HANA_PORT", "443")),
        hana_user=os.getenv("HANA_USER"),
        hana_password=os.getenv("HANA_PASSWORD"),
        hana_encrypt=_env_bool("HANA_ENCRYPT", True),
        hana_schema=_optional_schema(os.getenv("HANA_SCHEMA")),
        upload_max_bytes=upload_max_bytes,
        kg_base_iri=os.getenv("KG_BASE_IRI", "urn:dpp:kg:").rstrip("/#"),
        document_processing_model=os.getenv(
            "DOCUMENT_PROCESSING_MODEL", DEFAULT_DOCUMENT_PROCESSING_MODEL
        ),
        sparql_row_limit=int(os.getenv("KG_SPARQL_ROW_LIMIT", "100")),
        sparql_batch_size=int(os.getenv("KG_SPARQL_BATCH_SIZE", "400")),
        quality_report_batch_size=quality_report_batch_size,
        export_batch_workers=export_batch_workers,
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
