"""HANA table contracts and shared serialization helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

SPARQL_PROCEDURE = "SYS.SPARQL_EXECUTE"
_IDENTIFIER_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,126}$")


def _utc_naive(value: datetime | None) -> datetime | None:
    """Return a HANA-compatible naive UTC timestamp.

    Args:
        value: Optional timezone-aware or naive timestamp.

    Returns:
        Naive UTC timestamp, or ``None``.
    """

    if value is None:
        return None
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _json(value: Any) -> str:
    """Serialize a value into stable JSON suitable for HANA NCLOB columns."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def quote_identifier(identifier: str) -> str:
    """Return a safely quoted HANA identifier from a trusted constant.

    Args:
        identifier: Table or column name.

    Returns:
        Double-quoted normalized identifier.

    Raises:
        ValueError: If the identifier is not safe.
    """

    normalized = identifier.strip().upper()
    if not _IDENTIFIER_RE.fullmatch(normalized):
        raise ValueError(f"Unsafe HANA identifier: {identifier!r}")
    return f'"{normalized}"'


@dataclass(frozen=True)
class TableSpec:
    """DDL and required-column contract for one application-owned HANA table.

    Attributes:
        name: Table name.
        ddl: CREATE COLUMN TABLE statement used when the table is absent.
        required_columns: Column name -> HANA data-type contract; validated
            against existing tables at bootstrap.
        additive_columns: Column name -> full ``ALTER TABLE ... ADD`` column
            definition, applied when the column is missing from an existing
            table. This lets a new nullable column ship to an already-deployed
            landscape without a manual migration; only columns listed here are
            auto-added (never dropped or altered).
    """

    name: str
    ddl: str
    required_columns: dict[str, str]
    additive_columns: dict[str, str] = field(default_factory=dict)


TABLE_SPECS: tuple[TableSpec, ...] = (
    TableSpec(
        name="DPP_KG_AGENT_MEMORY",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_AGENT_MEMORY" (
          "CONTEXT_ID" NVARCHAR(36) NOT NULL,
          "MESSAGES" NCLOB NOT NULL,
          "OWNER_ID" NVARCHAR(256),
          "UPDATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("CONTEXT_ID")
        )
        """,
        required_columns={
            "CONTEXT_ID": "NVARCHAR",
            "MESSAGES": "NCLOB",
            "UPDATED_AT": "TIMESTAMP",
            "OWNER_ID": "NVARCHAR",
        },
        # Owner of the conversation (XSUAA user id); other users get 404. Added in place.
        additive_columns={
            "OWNER_ID": '"OWNER_ID" NVARCHAR(256)',
        },
    ),
    TableSpec(
        name="DPP_KG_MIGRATION",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_MIGRATION" (
          "VERSION" INTEGER NOT NULL,
          "APPLIED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("VERSION")
        )
        """,
        required_columns={"VERSION": "INTEGER", "APPLIED_AT": "TIMESTAMP"},
    ),
    TableSpec(
        name="DPP_KG_IMPORT_RUN",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_IMPORT_RUN" (
          "IMPORT_ID" NVARCHAR(36) NOT NULL,
          "ADAPTER" NVARCHAR(80) NOT NULL,
          "STATUS" NVARCHAR(20) NOT NULL,
          "CONTRACT_HASH" NVARCHAR(64),
          "DATASET_HASH" NVARCHAR(64),
          "CREATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          "STARTED_AT" TIMESTAMP,
          "FINISHED_AT" TIMESTAMP,
          "PROGRESS_CURRENT" INTEGER DEFAULT 0 NOT NULL,
          "PROGRESS_TOTAL" INTEGER DEFAULT 0 NOT NULL,
          "SOURCE_COUNT" INTEGER DEFAULT 0 NOT NULL,
          "RECORD_COUNT" INTEGER DEFAULT 0 NOT NULL,
          "ASSERTION_COUNT" INTEGER DEFAULT 0 NOT NULL,
          "IS_ACTIVE_RELEASE" TINYINT DEFAULT 0 NOT NULL,
          "ONTOLOGY_GRAPH_IRI" NVARCHAR(500),
          "DATA_GRAPH_IRI" NVARCHAR(500),
          "PROVENANCE_GRAPH_IRI" NVARCHAR(500),
          "REQUESTED_BY" NVARCHAR(256),
          "ERROR_MESSAGE" NCLOB,
          PRIMARY KEY ("IMPORT_ID")
        )
        """,
        required_columns={
            "IMPORT_ID": "NVARCHAR",
            "ADAPTER": "NVARCHAR",
            "STATUS": "NVARCHAR",
            "CONTRACT_HASH": "NVARCHAR",
            "DATASET_HASH": "NVARCHAR",
            "CREATED_AT": "TIMESTAMP",
            "STARTED_AT": "TIMESTAMP",
            "FINISHED_AT": "TIMESTAMP",
            "PROGRESS_CURRENT": "INTEGER",
            "PROGRESS_TOTAL": "INTEGER",
            "SOURCE_COUNT": "INTEGER",
            "RECORD_COUNT": "INTEGER",
            "ASSERTION_COUNT": "INTEGER",
            "IS_ACTIVE_RELEASE": "TINYINT",
            "ONTOLOGY_GRAPH_IRI": "NVARCHAR",
            "DATA_GRAPH_IRI": "NVARCHAR",
            "PROVENANCE_GRAPH_IRI": "NVARCHAR",
            "ERROR_MESSAGE": "NCLOB",
            "REQUESTED_BY": "NVARCHAR",
        },
        # Audit attribution (XSUAA user id): nullable, added in place on deployed landscapes.
        additive_columns={
            "REQUESTED_BY": '"REQUESTED_BY" NVARCHAR(256)',
        },
    ),
    TableSpec(
        name="DPP_KG_IMPORT_INPUT",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_IMPORT_INPUT" (
          "IMPORT_ID" NVARCHAR(36) NOT NULL,
          "INPUT_KIND" NVARCHAR(40) NOT NULL,
          "SOURCE_ROOT" NVARCHAR(1000) NOT NULL,
          "MANIFEST_JSON" NCLOB NOT NULL,
          "CREATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("IMPORT_ID")
        )
        """,
        required_columns={
            "IMPORT_ID": "NVARCHAR",
            "INPUT_KIND": "NVARCHAR",
            "SOURCE_ROOT": "NVARCHAR",
            "MANIFEST_JSON": "NCLOB",
            "CREATED_AT": "TIMESTAMP",
        },
    ),
    TableSpec(
        name="DPP_KG_FIELD_CONTRACT",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_FIELD_CONTRACT" (
          "CONTRACT_HASH" NVARCHAR(64) NOT NULL,
          "FIELD_ID" NVARCHAR(8) NOT NULL,
          "FIELD_NAME" NVARCHAR(300) NOT NULL,
          "FIELD_TYPE" NVARCHAR(200),
          "CARDINALITY" NVARCHAR(40),
          "GRANULARITY" NVARCHAR(100),
          "UNIT" NVARCHAR(100),
          "OBLIGATION" NVARCHAR(40),
          "POC_DISPOSITION" NVARCHAR(80) NOT NULL,
          "ACCESS_RIGHTS" NVARCHAR(100),
          "SOURCE_SYSTEM" NCLOB,
          "SOURCE_FIELD" NCLOB,
          "CALCULATION" NCLOB,
          "DEFINITION" NCLOB,
          "RAW_CONTRACT_JSON" NCLOB NOT NULL,
          "RECORDED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("CONTRACT_HASH", "FIELD_ID")
        )
        """,
        required_columns={
            "CONTRACT_HASH": "NVARCHAR",
            "FIELD_ID": "NVARCHAR",
            "FIELD_NAME": "NVARCHAR",
            "FIELD_TYPE": "NVARCHAR",
            "CARDINALITY": "NVARCHAR",
            "GRANULARITY": "NVARCHAR",
            "UNIT": "NVARCHAR",
            "OBLIGATION": "NVARCHAR",
            "POC_DISPOSITION": "NVARCHAR",
            "ACCESS_RIGHTS": "NVARCHAR",
            "SOURCE_SYSTEM": "NCLOB",
            "SOURCE_FIELD": "NCLOB",
            "CALCULATION": "NCLOB",
            "DEFINITION": "NCLOB",
            "RAW_CONTRACT_JSON": "NCLOB",
            "RECORDED_AT": "TIMESTAMP",
        },
    ),
    TableSpec(
        name="DPP_KG_SOURCE_SNAPSHOT",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_SOURCE_SNAPSHOT" (
          "SNAPSHOT_ID" NVARCHAR(36) NOT NULL,
          "IMPORT_ID" NVARCHAR(36) NOT NULL,
          "ADAPTER" NVARCHAR(80) NOT NULL,
          "SOURCE_KIND" NVARCHAR(160) NOT NULL,
          "LOCATOR" NVARCHAR(1000) NOT NULL,
          "CONTENT_HASH" NVARCHAR(64) NOT NULL,
          "SCHEMA_FINGERPRINT" NVARCHAR(64) NOT NULL,
          "OBSERVED_AT" TIMESTAMP,
          "INGESTED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          "METADATA_JSON" NCLOB NOT NULL,
          PRIMARY KEY ("SNAPSHOT_ID")
        )
        """,
        required_columns={
            "SNAPSHOT_ID": "NVARCHAR",
            "IMPORT_ID": "NVARCHAR",
            "ADAPTER": "NVARCHAR",
            "SOURCE_KIND": "NVARCHAR",
            "LOCATOR": "NVARCHAR",
            "CONTENT_HASH": "NVARCHAR",
            "SCHEMA_FINGERPRINT": "NVARCHAR",
            "OBSERVED_AT": "TIMESTAMP",
            "INGESTED_AT": "TIMESTAMP",
            "METADATA_JSON": "NCLOB",
        },
    ),
    TableSpec(
        name="DPP_KG_SOURCE_RECORD",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_SOURCE_RECORD" (
          "RECORD_ID" NVARCHAR(36) NOT NULL,
          "SNAPSHOT_ID" NVARCHAR(36) NOT NULL,
          "RECORD_LOCATOR" NVARCHAR(500) NOT NULL,
          "NATURAL_KEY" NVARCHAR(1000),
          "RAW_JSON" NCLOB NOT NULL,
          "NORMALIZED_JSON" NCLOB NOT NULL,
          "STATUS" NVARCHAR(30) NOT NULL,
          "RECORDED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("RECORD_ID")
        )
        """,
        required_columns={
            "RECORD_ID": "NVARCHAR",
            "SNAPSHOT_ID": "NVARCHAR",
            "RECORD_LOCATOR": "NVARCHAR",
            "NATURAL_KEY": "NVARCHAR",
            "RAW_JSON": "NCLOB",
            "NORMALIZED_JSON": "NCLOB",
            "STATUS": "NVARCHAR",
            "RECORDED_AT": "TIMESTAMP",
        },
    ),
    TableSpec(
        name="DPP_KG_ASSERTION",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_ASSERTION" (
          "ASSERTION_ID" NVARCHAR(36) NOT NULL,
          "IMPORT_ID" NVARCHAR(36) NOT NULL,
          "SUBJECT_ID" NVARCHAR(500) NOT NULL,
          "FIELD_ID" NVARCHAR(8) NOT NULL,
          "VIEW_KIND" NVARCHAR(30) NOT NULL,
          "NORMALIZED_VALUE_JSON" NCLOB NOT NULL,
          "RAW_VALUE_JSON" NCLOB,
          "VALUE_HASH" NVARCHAR(64) NOT NULL,
          "UNIT" NVARCHAR(100),
          "GRANULARITY" NVARCHAR(100),
          "SOURCE_SNAPSHOT_ID" NVARCHAR(36),
          "SOURCE_RECORD_ID" NVARCHAR(36),
          "OBSERVED_AT" TIMESTAMP,
          "RECORDED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          "EFFECTIVE_FROM" TIMESTAMP,
          "EFFECTIVE_TO" TIMESTAMP,
          "RULE_VERSION" NVARCHAR(100) NOT NULL,
          "MATCH_METHOD" NVARCHAR(100) NOT NULL,
          "CONFIDENCE" DECIMAL(5,4) NOT NULL,
          "INFERRED" TINYINT NOT NULL,
          "GOVERNANCE_STATUS" NVARCHAR(20) NOT NULL,
          PRIMARY KEY ("ASSERTION_ID")
        )
        """,
        required_columns={
            "ASSERTION_ID": "NVARCHAR",
            "IMPORT_ID": "NVARCHAR",
            "SUBJECT_ID": "NVARCHAR",
            "FIELD_ID": "NVARCHAR",
            "VIEW_KIND": "NVARCHAR",
            "NORMALIZED_VALUE_JSON": "NCLOB",
            "RAW_VALUE_JSON": "NCLOB",
            "VALUE_HASH": "NVARCHAR",
            "UNIT": "NVARCHAR",
            "GRANULARITY": "NVARCHAR",
            "SOURCE_SNAPSHOT_ID": "NVARCHAR",
            "SOURCE_RECORD_ID": "NVARCHAR",
            "OBSERVED_AT": "TIMESTAMP",
            "RECORDED_AT": "TIMESTAMP",
            "EFFECTIVE_FROM": "TIMESTAMP",
            "EFFECTIVE_TO": "TIMESTAMP",
            "RULE_VERSION": "NVARCHAR",
            "MATCH_METHOD": "NVARCHAR",
            "CONFIDENCE": "DECIMAL",
            "INFERRED": "TINYINT",
            "GOVERNANCE_STATUS": "NVARCHAR",
        },
    ),
    TableSpec(
        name="DPP_KG_ASSERTION_DERIVATION",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_ASSERTION_DERIVATION" (
          "ASSERTION_ID" NVARCHAR(36) NOT NULL,
          "INPUT_ASSERTION_ID" NVARCHAR(36) NOT NULL,
          PRIMARY KEY ("ASSERTION_ID", "INPUT_ASSERTION_ID")
        )
        """,
        required_columns={
            "ASSERTION_ID": "NVARCHAR",
            "INPUT_ASSERTION_ID": "NVARCHAR",
        },
    ),
    TableSpec(
        name="DPP_KG_FIELD_REVISION",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_FIELD_REVISION" (
          "REVISION_ID" NVARCHAR(36) NOT NULL,
          "SUBJECT_ID" NVARCHAR(500) NOT NULL,
          "FIELD_ID" NVARCHAR(8) NOT NULL,
          "VIEW_KIND" NVARCHAR(30) NOT NULL,
          "REVISION_NUMBER" INTEGER NOT NULL,
          "VALUE_SET_HASH" NVARCHAR(64) NOT NULL,
          "GOVERNANCE_STATUS" NVARCHAR(20) NOT NULL,
          "CREATED_AT" TIMESTAMP NOT NULL,
          "SUPERSEDES_REVISION_ID" NVARCHAR(36),
          PRIMARY KEY ("REVISION_ID")
        )
        """,
        required_columns={
            "REVISION_ID": "NVARCHAR",
            "SUBJECT_ID": "NVARCHAR",
            "FIELD_ID": "NVARCHAR",
            "VIEW_KIND": "NVARCHAR",
            "REVISION_NUMBER": "INTEGER",
            "VALUE_SET_HASH": "NVARCHAR",
            "GOVERNANCE_STATUS": "NVARCHAR",
            "CREATED_AT": "TIMESTAMP",
            "SUPERSEDES_REVISION_ID": "NVARCHAR",
        },
    ),
    TableSpec(
        name="DPP_KG_FIELD_REVISION_ASSERTION",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_FIELD_REVISION_ASSERTION" (
          "REVISION_ID" NVARCHAR(36) NOT NULL,
          "ASSERTION_ID" NVARCHAR(36) NOT NULL,
          PRIMARY KEY ("REVISION_ID", "ASSERTION_ID")
        )
        """,
        required_columns={"REVISION_ID": "NVARCHAR", "ASSERTION_ID": "NVARCHAR"},
    ),
    TableSpec(
        name="DPP_KG_VALIDATION",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_VALIDATION" (
          "FINDING_ID" NVARCHAR(36) NOT NULL,
          "IMPORT_ID" NVARCHAR(36) NOT NULL,
          "SEVERITY" NVARCHAR(20) NOT NULL,
          "CODE" NVARCHAR(100) NOT NULL,
          "MESSAGE" NCLOB NOT NULL,
          "SNAPSHOT_ID" NVARCHAR(36),
          "RECORD_ID" NVARCHAR(36),
          "CREATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("FINDING_ID")
        )
        """,
        required_columns={
            "FINDING_ID": "NVARCHAR",
            "IMPORT_ID": "NVARCHAR",
            "SEVERITY": "NVARCHAR",
            "CODE": "NVARCHAR",
            "MESSAGE": "NCLOB",
            "SNAPSHOT_ID": "NVARCHAR",
            "RECORD_ID": "NVARCHAR",
            "CREATED_AT": "TIMESTAMP",
        },
    ),
    TableSpec(
        name="DPP_KG_DPP_VERSION",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_DPP_VERSION" (
          "DPP_VERSION_ID" NVARCHAR(36) NOT NULL,
          "DPP_UUID" NVARCHAR(36) NOT NULL,
          "MODEL_ID" NVARCHAR(40) NOT NULL,
          "VERSION" NVARCHAR(40) NOT NULL,
          "CONTRACT_HASH" NVARCHAR(64) NOT NULL,
          "PROJECTION_HASH" NVARCHAR(64) NOT NULL,
          "ISSUED_AT" TIMESTAMP NOT NULL,
          "UPDATED_AT" TIMESTAMP NOT NULL,
          PRIMARY KEY ("DPP_VERSION_ID")
        )
        """,
        required_columns={
            "DPP_VERSION_ID": "NVARCHAR",
            "DPP_UUID": "NVARCHAR",
            "MODEL_ID": "NVARCHAR",
            "VERSION": "NVARCHAR",
            "CONTRACT_HASH": "NVARCHAR",
            "PROJECTION_HASH": "NVARCHAR",
            "ISSUED_AT": "TIMESTAMP",
            "UPDATED_AT": "TIMESTAMP",
        },
    ),
    TableSpec(
        name="DPP_KG_DPP_VERSION_FIELD",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_DPP_VERSION_FIELD" (
          "DPP_VERSION_ID" NVARCHAR(36) NOT NULL,
          "SUBJECT_ID" NVARCHAR(500) NOT NULL,
          "FIELD_ID" NVARCHAR(8) NOT NULL,
          "VIEW_KIND" NVARCHAR(30) NOT NULL,
          "REVISION_ID" NVARCHAR(36) NOT NULL,
          "PUBLISHED_AT" TIMESTAMP NOT NULL,
          PRIMARY KEY ("DPP_VERSION_ID", "SUBJECT_ID", "FIELD_ID", "VIEW_KIND")
        )
        """,
        required_columns={
            "DPP_VERSION_ID": "NVARCHAR",
            "SUBJECT_ID": "NVARCHAR",
            "FIELD_ID": "NVARCHAR",
            "VIEW_KIND": "NVARCHAR",
            "REVISION_ID": "NVARCHAR",
            "PUBLISHED_AT": "TIMESTAMP",
        },
    ),
    TableSpec(
        name="DPP_KG_QUALITY_JOB",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_QUALITY_JOB" (
          "JOB_ID" NVARCHAR(36) NOT NULL,
          "STATUS" NVARCHAR(20) NOT NULL,
          "PDF_FILENAME" NVARCHAR(500) NOT NULL,
          "PDF_SHA256" NVARCHAR(64) NOT NULL,
          "MIME_TYPE" NVARCHAR(120),
          "REPORT_NUMBER" NVARCHAR(200),
          "MATERIAL_ID" NVARCHAR(40),
          "SUBJECT_TYPE" NVARCHAR(20),
          "SUBJECT_IRI" NVARCHAR(500),
          "PRODUCT_RESOLVED" TINYINT DEFAULT 0 NOT NULL,
          "ONTOLOGY_GRAPH_IRI" NVARCHAR(500),
          "DATA_GRAPH_IRI" NVARCHAR(500),
          "PROVENANCE_GRAPH_IRI" NVARCHAR(500),
          "OBSERVATION_COUNT" INTEGER DEFAULT 0 NOT NULL,
          "IS_ACTIVE_RELEASE" TINYINT DEFAULT 0 NOT NULL,
          "PROGRESS_CURRENT" INTEGER DEFAULT 0 NOT NULL,
          "PROGRESS_TOTAL" INTEGER DEFAULT 0 NOT NULL,
          "FINDING" NCLOB,
          "ERROR_MESSAGE" NCLOB,
          "EXTRACTED_REPORT_JSON" NCLOB,
          "RESOLUTION_JSON" NCLOB,
          "REQUESTED_BY" NVARCHAR(256),
          "REVIEWED_BY" NVARCHAR(256),
          "REVIEWED_AT" TIMESTAMP,
          "CREATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          "STARTED_AT" TIMESTAMP,
          "FINISHED_AT" TIMESTAMP,
          PRIMARY KEY ("JOB_ID")
        )
        """,
        required_columns={
            "JOB_ID": "NVARCHAR",
            "STATUS": "NVARCHAR",
            "PDF_FILENAME": "NVARCHAR",
            "PDF_SHA256": "NVARCHAR",
            "MIME_TYPE": "NVARCHAR",
            "REPORT_NUMBER": "NVARCHAR",
            "MATERIAL_ID": "NVARCHAR",
            "SUBJECT_TYPE": "NVARCHAR",
            "SUBJECT_IRI": "NVARCHAR",
            "PRODUCT_RESOLVED": "TINYINT",
            "ONTOLOGY_GRAPH_IRI": "NVARCHAR",
            "DATA_GRAPH_IRI": "NVARCHAR",
            "PROVENANCE_GRAPH_IRI": "NVARCHAR",
            "OBSERVATION_COUNT": "INTEGER",
            "IS_ACTIVE_RELEASE": "TINYINT",
            "PROGRESS_CURRENT": "INTEGER",
            "PROGRESS_TOTAL": "INTEGER",
            "FINDING": "NCLOB",
            "ERROR_MESSAGE": "NCLOB",
            "EXTRACTED_REPORT_JSON": "NCLOB",
            "RESOLUTION_JSON": "NCLOB",
            "CREATED_AT": "TIMESTAMP",
            "STARTED_AT": "TIMESTAMP",
            "FINISHED_AT": "TIMESTAMP",
            "REQUESTED_BY": "NVARCHAR",
            "REVIEWED_BY": "NVARCHAR",
            "REVIEWED_AT": "TIMESTAMP",
        },
        # Ship the draft/confirm columns to already-deployed landscapes without
        # a manual migration; both are nullable NCLOB, safe to add in place.
        additive_columns={
            "EXTRACTED_REPORT_JSON": '"EXTRACTED_REPORT_JSON" NCLOB',
            "RESOLUTION_JSON": '"RESOLUTION_JSON" NCLOB',
            "REQUESTED_BY": '"REQUESTED_BY" NVARCHAR(256)',
            "REVIEWED_BY": '"REVIEWED_BY" NVARCHAR(256)',
            "REVIEWED_AT": '"REVIEWED_AT" TIMESTAMP',
        },
    ),
    TableSpec(
        name="DPP_KG_EXPORT_JOB",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_EXPORT_JOB" (
          "JOB_ID" NVARCHAR(36) NOT NULL,
          "STATUS" NVARCHAR(20) NOT NULL,
          "VIEW_KIND" NVARCHAR(40) NOT NULL,
          "ENVELOPE" TINYINT DEFAULT 0 NOT NULL,
          "INCLUDE_MISSING" TINYINT DEFAULT 0 NOT NULL,
          "MODEL_IDS_JSON" NCLOB,
          "PROGRESS_CURRENT" INTEGER DEFAULT 0 NOT NULL,
          "PROGRESS_TOTAL" INTEGER DEFAULT 0 NOT NULL,
          "PRODUCT_COUNT" INTEGER DEFAULT 0 NOT NULL,
          "ERROR_COUNT" INTEGER DEFAULT 0 NOT NULL,
          "ZIP_PATH" NVARCHAR(1000),
          "ZIP_FILENAME" NVARCHAR(500),
          "ERROR_MESSAGE" NCLOB,
          "REQUESTED_BY" NVARCHAR(256),
          "CREATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          "STARTED_AT" TIMESTAMP,
          "FINISHED_AT" TIMESTAMP,
          PRIMARY KEY ("JOB_ID")
        )
        """,
        required_columns={
            "JOB_ID": "NVARCHAR",
            "STATUS": "NVARCHAR",
            "VIEW_KIND": "NVARCHAR",
            "ENVELOPE": "TINYINT",
            "INCLUDE_MISSING": "TINYINT",
            "MODEL_IDS_JSON": "NCLOB",
            "PROGRESS_CURRENT": "INTEGER",
            "PROGRESS_TOTAL": "INTEGER",
            "PRODUCT_COUNT": "INTEGER",
            "ERROR_COUNT": "INTEGER",
            "ZIP_PATH": "NVARCHAR",
            "ZIP_FILENAME": "NVARCHAR",
            "ERROR_MESSAGE": "NCLOB",
            "CREATED_AT": "TIMESTAMP",
            "STARTED_AT": "TIMESTAMP",
            "FINISHED_AT": "TIMESTAMP",
            "REQUESTED_BY": "NVARCHAR",
        },
        # Audit attribution (XSUAA user id): nullable, added in place on deployed landscapes.
        additive_columns={
            "REQUESTED_BY": '"REQUESTED_BY" NVARCHAR(256)',
        },
    ),
    TableSpec(
        name="DPP_KG_FIELD_AUTHORITY",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_FIELD_AUTHORITY" (
          "FIELD_ID" NVARCHAR(8) NOT NULL,
          "AUTHORITATIVE_SOURCE" NVARCHAR(10) NOT NULL,
          "SOURCE_COMMENT" NVARCHAR(500),
          "UPDATED_BY" NVARCHAR(256),
          "UPDATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("FIELD_ID")
        )
        """,
        required_columns={
            "FIELD_ID": "NVARCHAR",
            "AUTHORITATIVE_SOURCE": "NVARCHAR",
            "SOURCE_COMMENT": "NVARCHAR",
            "UPDATED_AT": "TIMESTAMP",
            "UPDATED_BY": "NVARCHAR",
        },
        # Audit attribution (XSUAA user id): nullable, added in place on deployed landscapes.
        additive_columns={
            "UPDATED_BY": '"UPDATED_BY" NVARCHAR(256)',
        },
    ),
    TableSpec(
        name="DPP_KG_CRITICALITY_SETTINGS",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_CRITICALITY_SETTINGS" (
          "FIELD_ID" NVARCHAR(8) NOT NULL,
          "CRITICALITY" NVARCHAR(10) NOT NULL,
          "EMPTY_NOT_APPLICABLE" TINYINT DEFAULT 0 NOT NULL,
          "UPDATED_BY" NVARCHAR(256),
          "UPDATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("FIELD_ID")
        )
        """,
        required_columns={
            "FIELD_ID": "NVARCHAR",
            "CRITICALITY": "NVARCHAR",
            "EMPTY_NOT_APPLICABLE": "TINYINT",
            "UPDATED_AT": "TIMESTAMP",
            "UPDATED_BY": "NVARCHAR",
        },
        # 1 = an empty value is "not applicable", not a gap. Added in place on
        # already-deployed landscapes; existing rows default to 0 (a gap).
        additive_columns={
            "EMPTY_NOT_APPLICABLE": '"EMPTY_NOT_APPLICABLE" TINYINT DEFAULT 0 NOT NULL',
            "UPDATED_BY": '"UPDATED_BY" NVARCHAR(256)',
        },
    ),
    TableSpec(
        name="DPP_KG_LLM_USAGE",
        ddl="""
        CREATE COLUMN TABLE "DPP_KG_LLM_USAGE" (
          "EVENT_ID" NVARCHAR(36) NOT NULL,
          "EVENT_TIME" TIMESTAMP NOT NULL,
          "ROUTE" NVARCHAR(200),
          "METHOD" NVARCHAR(20),
          "OPERATION" NVARCHAR(80),
          "MODEL" NVARCHAR(120),
          "PROVIDER" NVARCHAR(60),
          "LLM_ENDPOINT" NVARCHAR(60),
          "SUBJECT_TYPE" NVARCHAR(20),
          "SUBJECT_ID" NVARCHAR(40),
          "CORRELATION_ID" NVARCHAR(64),
          "USER_HASH" NVARCHAR(64),
          "ACTOR_TYPE" NVARCHAR(20),
          "TURN_INDEX" INTEGER,
          "INPUT_TOKENS" INTEGER DEFAULT 0 NOT NULL,
          "CACHE_READ_INPUT_TOKENS" INTEGER DEFAULT 0 NOT NULL,
          "CACHE_WRITE_INPUT_TOKENS" INTEGER DEFAULT 0 NOT NULL,
          "INPUT_TOTAL_TOKENS" INTEGER DEFAULT 0 NOT NULL,
          "OUTPUT_TOKENS" INTEGER DEFAULT 0 NOT NULL,
          "REASONING_OUTPUT_TOKENS" INTEGER DEFAULT 0 NOT NULL,
          "TOTAL_TOKENS" INTEGER DEFAULT 0 NOT NULL,
          "LATENCY_MS" INTEGER,
          "OUTCOME" NVARCHAR(20),
          "RECORDED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL,
          PRIMARY KEY ("EVENT_ID")
        )
        """,
        required_columns={
            "EVENT_ID": "NVARCHAR",
            "EVENT_TIME": "TIMESTAMP",
            "ROUTE": "NVARCHAR",
            "METHOD": "NVARCHAR",
            "OPERATION": "NVARCHAR",
            "MODEL": "NVARCHAR",
            "PROVIDER": "NVARCHAR",
            "LLM_ENDPOINT": "NVARCHAR",
            "SUBJECT_TYPE": "NVARCHAR",
            "SUBJECT_ID": "NVARCHAR",
            "CORRELATION_ID": "NVARCHAR",
            "USER_HASH": "NVARCHAR",
            "ACTOR_TYPE": "NVARCHAR",
            "TURN_INDEX": "INTEGER",
            "INPUT_TOKENS": "INTEGER",
            "CACHE_READ_INPUT_TOKENS": "INTEGER",
            "CACHE_WRITE_INPUT_TOKENS": "INTEGER",
            "INPUT_TOTAL_TOKENS": "INTEGER",
            "OUTPUT_TOKENS": "INTEGER",
            "REASONING_OUTPUT_TOKENS": "INTEGER",
            "TOTAL_TOKENS": "INTEGER",
            "LATENCY_MS": "INTEGER",
            "OUTCOME": "NVARCHAR",
            "RECORDED_AT": "TIMESTAMP",
        },
    ),
)
