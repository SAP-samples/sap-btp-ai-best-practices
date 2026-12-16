"""Persist full conversation state for the embedded agent.

Three stores implement the same ``ConversationStore`` contract:
* ``NullConversationStore``: no-op, for the single-turn AI guidance card
  (its final cards are stored in ``ARCF_AI_GUIDANCE`` instead).
* ``HanaConversationStore``: ``ARCF_AGENT_MEMORY`` table, multi-instance safe
  (lease + optimistic version). Used by the chat assistant in production.
* ``InMemoryConversationStore``: process-local dictionary with the same lease
  and version rules, for unit tests and local runs without SAP HANA.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    messages_from_dict,
    messages_to_dict,
)

from ..db.connection import refuse_hana_inside_pytest
from .config import MemorySettings

ConnectionFactory = Callable[[], Any]
PAYLOAD_FORMAT = 2
_HANA_UNIQUE_VIOLATION = 301

_CORE_COLUMNS = {
    "CONTEXT_ID": ("NVARCHAR", "FALSE"),
    "MESSAGES": ("NCLOB", "FALSE"),
    "UPDATED_AT": ("TIMESTAMP", "FALSE"),
}

_V2_COLUMNS = {
    "PENDING_ACTION": (("NCLOB", "TRUE"), '"PENDING_ACTION" NCLOB'),
    "VERSION": (("BIGINT", "FALSE"), '"VERSION" BIGINT DEFAULT 0 NOT NULL'),
    "LEASE_OWNER": (("NVARCHAR", "TRUE"), '"LEASE_OWNER" NVARCHAR(64)'),
    "LEASE_EXPIRES_AT": (("TIMESTAMP", "TRUE"), '"LEASE_EXPIRES_AT" TIMESTAMP'),
}


class ContextBusyError(RuntimeError):
    """Raised when another request holds the lease for a conversation context."""


class ConcurrentUpdateError(RuntimeError):
    """Raised when a save would overwrite a newer version of a conversation."""


@dataclass
class StoredConversation:
    """Hold one context's persisted state as read at the start of a turn."""

    messages: list[BaseMessage] = field(default_factory=list)
    version: int = 0
    pending_action: dict[str, Any] | None = None


class ConversationStore(Protocol):
    """Define the persistence and concurrency contract required by AgentRuntime."""

    def ensure(self) -> None: ...
    def acquire(self, context_id: str, owner: str, lease_seconds: int) -> bool: ...
    def load(self, context_id: str) -> StoredConversation: ...
    def save(
        self,
        context_id: str,
        owner: str,
        expected_version: int,
        messages: list[BaseMessage],
        pending_action: dict[str, Any] | None,
    ) -> None: ...
    def release(self, context_id: str, owner: str) -> None: ...
    def clear(self, context_id: str) -> None: ...
    def close(self) -> None: ...


class NullConversationStore:
    """No-op conversation store for single-turn diagnostic invocations."""

    def ensure(self) -> None:
        return None

    def acquire(self, context_id: str, owner: str, lease_seconds: int) -> bool:
        return True

    def load(self, context_id: str) -> StoredConversation:
        return StoredConversation()

    def save(
        self,
        context_id: str,
        owner: str,
        expected_version: int,
        messages: list[BaseMessage],
        pending_action: dict[str, Any] | None,
    ) -> None:
        return None

    def release(self, context_id: str, owner: str) -> None:
        return None

    def clear(self, context_id: str) -> None:
        return None

    def close(self) -> None:
        return None


class InMemoryConversationStore:
    """Process-local conversation store with the same lease and version rules as HANA.

    Messages are kept as serialized JSON (like the HANA store) so tests catch
    messages that would not survive a real save/load round trip.
    """

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def ensure(self) -> None:
        return None

    def acquire(self, context_id: str, owner: str, lease_seconds: int) -> bool:
        """Take the lease when it is free, expired or already held by ``owner``."""
        now = time.monotonic()
        with self._lock:
            row = self._rows.setdefault(
                context_id,
                {"messages": None, "pending": None, "version": 0, "owner": None, "expires": 0.0},
            )
            if row["owner"] not in (None, owner) and row["expires"] > now:
                return False
            row["owner"] = owner
            row["expires"] = now + lease_seconds
            return True

    def load(self, context_id: str) -> StoredConversation:
        with self._lock:
            row = self._rows.get(context_id)
            if not row or row["messages"] is None:
                return StoredConversation(version=row["version"] if row else 0)
            return StoredConversation(
                messages=_decode_messages(row["messages"], context_id),
                version=row["version"],
                pending_action=json.loads(row["pending"]) if row["pending"] else None,
            )

    def save(
        self,
        context_id: str,
        owner: str,
        expected_version: int,
        messages: list[BaseMessage],
        pending_action: dict[str, Any] | None,
    ) -> None:
        with self._lock:
            row = self._rows.get(context_id)
            if row is None or row["owner"] != owner:
                raise ConcurrentUpdateError(f"Lease for {context_id!r} is not held by this request")
            if row["version"] != expected_version:
                raise ConcurrentUpdateError(f"Conversation {context_id!r} changed during this turn")
            row["messages"] = _encode_messages(messages)
            row["pending"] = json.dumps(pending_action) if pending_action else None
            row["version"] += 1
            row["owner"] = None
            row["expires"] = 0.0

    def release(self, context_id: str, owner: str) -> None:
        with self._lock:
            row = self._rows.get(context_id)
            if row and row["owner"] == owner:
                row["owner"] = None
                row["expires"] = 0.0

    def clear(self, context_id: str) -> None:
        with self._lock:
            self._rows.pop(context_id, None)

    def close(self) -> None:
        return None


class HanaConversationStore:
    """Store one leased, versioned JSON conversation row per context in SAP HANA."""

    def __init__(
        self,
        settings: MemorySettings,
        connection_factory: ConnectionFactory | None = None,
    ) -> None:
        self.table_name = settings.table_name
        self._connection_factory = connection_factory or _hana_connection
        self._ready = False
        self._lock = threading.Lock()

    @property
    def quoted_table(self) -> str:
        return f'"{self.table_name}"'

    def ensure(self) -> None:
        """Create the memory table, or migrate and validate an existing one."""
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            connection = self._connection_factory()
            cursor = connection.cursor()
            try:
                cursor.execute("SELECT CURRENT_SCHEMA FROM DUMMY")
                schema = cursor.fetchone()[0]
                cursor.execute(
                    "SELECT COUNT(*) FROM SYS.TABLES WHERE SCHEMA_NAME = ? AND TABLE_NAME = ?",
                    (schema, self.table_name),
                )
                if cursor.fetchone()[0]:
                    self._migrate(cursor, schema)
                else:
                    cursor.execute(
                        f"""
                        CREATE COLUMN TABLE {self.quoted_table} (
                          "CONTEXT_ID" NVARCHAR(256) NOT NULL PRIMARY KEY,
                          "MESSAGES" NCLOB NOT NULL,
                          "PENDING_ACTION" NCLOB,
                          "VERSION" BIGINT DEFAULT 0 NOT NULL,
                          "LEASE_OWNER" NVARCHAR(64),
                          "LEASE_EXPIRES_AT" TIMESTAMP,
                          "UPDATED_AT" TIMESTAMP DEFAULT CURRENT_UTCTIMESTAMP NOT NULL
                        )
                        """
                    )
                connection.commit()
                self._ready = True
            finally:
                cursor.close()
                connection.close()

    def acquire(self, context_id: str, owner: str, lease_seconds: int) -> bool:
        """Try once to take the lease for a context."""
        self.ensure()
        connection = self._connection_factory()
        cursor = connection.cursor()
        try:
            cursor.execute(
                f"""
                UPDATE {self.quoted_table}
                SET "LEASE_OWNER" = ?,
                    "LEASE_EXPIRES_AT" = ADD_SECONDS(CURRENT_UTCTIMESTAMP, ?)
                WHERE "CONTEXT_ID" = ?
                  AND ("LEASE_OWNER" IS NULL OR "LEASE_EXPIRES_AT" < CURRENT_UTCTIMESTAMP)
                """,
                (owner, lease_seconds, context_id),
            )
            updated = cursor.rowcount
            connection.commit()
            if updated == 1:
                cursor.execute(
                    f'SELECT "LEASE_OWNER" FROM {self.quoted_table} WHERE "CONTEXT_ID" = ?',
                    (context_id,),
                )
                row = cursor.fetchone()
                return bool(row) and row[0] == owner

            cursor.execute(
                f'SELECT COUNT(*) FROM {self.quoted_table} WHERE "CONTEXT_ID" = ?',
                (context_id,),
            )
            if cursor.fetchone()[0]:
                return False
            try:
                cursor.execute(
                    f"""
                    INSERT INTO {self.quoted_table}
                      ("CONTEXT_ID", "MESSAGES", "VERSION", "LEASE_OWNER", "LEASE_EXPIRES_AT")
                    VALUES (?, ?, 0, ?, ADD_SECONDS(CURRENT_UTCTIMESTAMP, ?))
                    """,
                    (context_id, _encode_messages([]), owner, lease_seconds),
                )
                connection.commit()
            except Exception as exc:
                if getattr(exc, "errorcode", None) == _HANA_UNIQUE_VIOLATION:
                    return False
                raise
            return True
        finally:
            cursor.close()
            connection.close()

    def load(self, context_id: str) -> StoredConversation:
        """Load and decode the stored state for one context."""
        self.ensure()
        connection = self._connection_factory()
        cursor = connection.cursor()
        try:
            cursor.execute(
                f"""
                SELECT "MESSAGES", "PENDING_ACTION", "VERSION"
                FROM {self.quoted_table} WHERE "CONTEXT_ID" = ?
                """,
                (context_id,),
            )
            row = cursor.fetchone()
            if not row:
                return StoredConversation()
            pending = json.loads(row[1]) if row[1] else None
            return StoredConversation(
                messages=_decode_messages(row[0], context_id),
                version=int(row[2]),
                pending_action=pending,
            )
        finally:
            cursor.close()
            connection.close()

    def save(
        self,
        context_id: str,
        owner: str,
        expected_version: int,
        messages: list[BaseMessage],
        pending_action: dict[str, Any] | None,
    ) -> None:
        """Write the new state, bump the version, and release the lease atomically."""
        self.ensure()
        pending = (
            json.dumps(pending_action, ensure_ascii=False) if pending_action else None
        )
        connection = self._connection_factory()
        cursor = connection.cursor()
        try:
            cursor.execute(
                f"""
                UPDATE {self.quoted_table}
                SET "MESSAGES" = ?,
                    "PENDING_ACTION" = ?,
                    "VERSION" = "VERSION" + 1,
                    "LEASE_OWNER" = NULL,
                    "LEASE_EXPIRES_AT" = NULL,
                    "UPDATED_AT" = CURRENT_UTCTIMESTAMP
                WHERE "CONTEXT_ID" = ? AND "VERSION" = ? AND "LEASE_OWNER" = ?
                """,
                (_encode_messages(messages), pending, context_id, expected_version, owner),
            )
            updated = cursor.rowcount
            connection.commit()
        finally:
            cursor.close()
            connection.close()
        if updated != 1:
            raise ConcurrentUpdateError(
                f"Conversation {context_id!r} changed or its lease expired during the turn"
            )

    def release(self, context_id: str, owner: str) -> None:
        """Release the lease without writing state, if owner still holds it."""
        self.ensure()
        connection = self._connection_factory()
        cursor = connection.cursor()
        try:
            cursor.execute(
                f"""
                UPDATE {self.quoted_table}
                SET "LEASE_OWNER" = NULL, "LEASE_EXPIRES_AT" = NULL
                WHERE "CONTEXT_ID" = ? AND "LEASE_OWNER" = ?
                """,
                (context_id, owner),
            )
            connection.commit()
        finally:
            cursor.close()
            connection.close()

    def clear(self, context_id: str) -> None:
        """Delete a context row using a bound value parameter."""
        self.ensure()
        connection = self._connection_factory()
        cursor = connection.cursor()
        try:
            cursor.execute(
                f'DELETE FROM {self.quoted_table} WHERE "CONTEXT_ID" = ?',
                (context_id,),
            )
            connection.commit()
        finally:
            cursor.close()
            connection.close()

    def close(self) -> None:
        return None

    def _columns(self, cursor: Any, schema: str) -> dict[str, tuple[Any, ...]]:
        cursor.execute(
            """
            SELECT COLUMN_NAME, DATA_TYPE_NAME, IS_NULLABLE, LENGTH
            FROM SYS.TABLE_COLUMNS
            WHERE SCHEMA_NAME = ? AND TABLE_NAME = ?
            """,
            (schema, self.table_name),
        )
        return {row[0]: (row[1], row[2], row[3]) for row in cursor.fetchall()}

    def _migrate(self, cursor: Any, schema: str) -> None:
        actual = self._columns(cursor, schema)
        missing = [name for name in _V2_COLUMNS if name not in actual]
        if missing and all(name in actual for name in _CORE_COLUMNS):
            for name in missing:
                try:
                    cursor.execute(
                        f"ALTER TABLE {self.quoted_table} ADD ({_V2_COLUMNS[name][1]})"
                    )
                except Exception:
                    pass
            actual = self._columns(cursor, schema)

        expected = {
            **_CORE_COLUMNS,
            **{name: spec[0] for name, spec in _V2_COLUMNS.items()},
        }
        problems: list[str] = []
        for column, contract in expected.items():
            value = actual.get(column)
            if value is None or value[:2] != contract:
                problems.append(f"{column}: expected {contract}, got {value}")
        context = actual.get("CONTEXT_ID")
        if context and context[2] != 256:
            problems.append(f"CONTEXT_ID: expected length 256, got {context[2]}")
        if problems:
            raise RuntimeError(
                f"HANA table {schema}.{self.table_name} has an incompatible contract: "
                + "; ".join(problems)
            )


def create_conversation_store(settings: MemorySettings) -> ConversationStore:
    """Return the store selected by ``memory.enabled`` and ``memory.backend``."""
    if not settings.enabled:
        return NullConversationStore()
    if settings.backend == "memory":
        return InMemoryConversationStore()
    return HanaConversationStore(settings)


def _encode_messages(messages: list[BaseMessage]) -> str:
    return json.dumps(
        {"format": PAYLOAD_FORMAT, "messages": messages_to_dict(messages)},
        ensure_ascii=False,
    )


def _decode_messages(raw: str, context_id: str) -> list[BaseMessage]:
    payload = json.loads(raw)
    if isinstance(payload, dict) and payload.get("format") == PAYLOAD_FORMAT:
        return messages_from_dict(payload["messages"])
    if isinstance(payload, list):
        converted: list[BaseMessage] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            if item.get("role") == "user":
                converted.append(HumanMessage(content=str(item["content"])))
            elif item.get("role") == "assistant":
                converted.append(AIMessage(content=str(item["content"])))
        return converted
    raise RuntimeError(f"Invalid conversation JSON for context {context_id!r}")


def _hana_connection() -> Any:
    from hdbcli import dbapi

    refuse_hana_inside_pytest()
    required = ["HANA_ADDRESS", "HANA_PORT", "HANA_USER", "HANA_PASSWORD"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Missing HANA environment variable(s): {', '.join(missing)}")
    # Same optional schema override as the app engine (app.db.connection), so
    # ARCF_AGENT_MEMORY lives next to the ARCF_* tables.
    schema = (os.getenv("HANA_SCHEMA") or "").strip()
    extra: dict[str, Any] = {"currentSchema": schema} if schema else {}
    return dbapi.connect(
        address=os.environ["HANA_ADDRESS"],
        port=int(os.environ["HANA_PORT"]),
        user=os.environ["HANA_USER"],
        password=os.environ["HANA_PASSWORD"],
        encrypt=_as_bool(os.getenv("HANA_ENCRYPT", "true")),
        sslValidateCertificate=_as_bool(
            os.getenv("HANA_SSL_VALIDATE_CERTIFICATE", "true")
        ),
        **extra,
    )


def _as_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")
