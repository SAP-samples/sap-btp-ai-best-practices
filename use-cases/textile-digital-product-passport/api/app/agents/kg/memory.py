"""Define bounded conversation persistence used by the agent runtime."""

from __future__ import annotations

import json
import threading
from contextlib import AbstractContextManager
from typing import Any, Callable, Protocol

from .config import MemorySettings

Conversation = list[dict[str, str]]
ConnectionFactory = Callable[[], AbstractContextManager[Any]]


class ConversationStore(Protocol):
    """Define the persistence contract required by ``AgentRuntime``."""

    max_messages: int

    def ensure(self) -> None:
        """Create or validate backing storage."""

    def load(self, context_id: str) -> Conversation:
        """Return stored user and assistant turns for one context."""

    def save(self, context_id: str, messages: Conversation) -> None:
        """Replace one context with its latest bounded turns."""

    def clear(self, context_id: str) -> None:
        """Delete one context when present."""

    def close(self) -> None:
        """Release persistence resources."""


class NullConversationStore:
    """Provide a no-op store for isolated runtime tests."""

    def __init__(self, max_messages: int = 40) -> None:
        """Initialize the store with the production retention bound."""

        self.max_messages = max_messages

    def ensure(self) -> None:
        """Perform no setup."""

    def load(self, context_id: str) -> Conversation:
        """Return no stored messages."""

        return []

    def save(self, context_id: str, messages: Conversation) -> None:
        """Discard messages intentionally."""

    def clear(self, context_id: str) -> None:
        """Clear nothing intentionally."""

    def close(self) -> None:
        """Release no resources."""


class HanaConversationStore:
    """Store one bounded JSON conversation row per UUID in SAP HANA."""

    def __init__(
        self,
        settings: MemorySettings,
        connection_factory: ConnectionFactory,
        ensure_schema: Callable[[], str],
    ) -> None:
        """Initialize the store around the application's existing repository.

        Args:
            settings: Validated table name and retention limit.
            connection_factory: Repository context manager for short HANA sessions.
            ensure_schema: Existing repository bootstrap and contract validation.
        """

        self.table_name = settings.table_name
        self.max_messages = settings.max_messages
        self._connection_factory = connection_factory
        self._ensure_schema = ensure_schema
        self._ready = False
        self._lock = threading.Lock()

    @property
    def quoted_table(self) -> str:
        """Return the compile-time validated quoted HANA table name."""

        return f'"{self.table_name}"'

    def ensure(self) -> None:
        """Create or validate all app-owned tables through the shared bootstrap."""

        if self._ready:
            return
        with self._lock:
            if not self._ready:
                self._ensure_schema()
                self._ready = True

    def load(self, context_id: str) -> Conversation:
        """Load valid user/final-assistant messages for one context."""

        self.ensure()
        with self._connection_factory() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f'SELECT "MESSAGES" FROM {self.quoted_table} '
                    'WHERE "CONTEXT_ID" = ?',
                    (context_id,),
                )
                row = cursor.fetchone()
            finally:
                cursor.close()
        if not row:
            return []
        payload = json.loads(row[0])
        if not isinstance(payload, list):
            raise RuntimeError("Stored agent conversation is not a JSON list")
        return [
            {"role": str(item["role"]), "content": str(item["content"])}
            for item in payload
            if isinstance(item, dict)
            and item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
        ][-self.max_messages :]

    def save(self, context_id: str, messages: Conversation) -> None:
        """Upsert the latest bounded user/final-assistant conversation."""

        self.ensure()
        retained = [
            item
            for item in messages
            if item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
        ][-self.max_messages :]
        payload = json.dumps(retained, ensure_ascii=False, separators=(",", ":"))
        with self._connection_factory() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    MERGE INTO {self.quoted_table} AS target
                    USING (
                      SELECT ? AS "CONTEXT_ID", ? AS "MESSAGES" FROM DUMMY
                    ) AS source
                    ON target."CONTEXT_ID" = source."CONTEXT_ID"
                    WHEN MATCHED THEN UPDATE SET
                      target."MESSAGES" = source."MESSAGES",
                      target."UPDATED_AT" = CURRENT_UTCTIMESTAMP
                    WHEN NOT MATCHED THEN
                      INSERT ("CONTEXT_ID", "MESSAGES", "UPDATED_AT")
                      VALUES (
                        source."CONTEXT_ID", source."MESSAGES",
                        CURRENT_UTCTIMESTAMP
                      )
                    """,
                    (context_id, payload),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def clear(self, context_id: str) -> None:
        """Delete a context idempotently using a bound value."""

        self.ensure()
        with self._connection_factory() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f'DELETE FROM {self.quoted_table} WHERE "CONTEXT_ID" = ?',
                    (context_id,),
                )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def close(self) -> None:
        """Release no resources because every operation is short-lived."""
