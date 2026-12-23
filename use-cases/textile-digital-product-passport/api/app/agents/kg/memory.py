"""Define bounded conversation persistence used by the agent runtime."""

from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import AbstractContextManager
from typing import Any, Callable, Protocol

from .config import MemorySettings

Conversation = list[dict[str, str]]
ConnectionFactory = Callable[[], AbstractContextManager[Any]]

logger = logging.getLogger(__name__)

# Minimum time between two retention purges triggered by saves.
PURGE_INTERVAL_SECONDS = 3600


class ContextOwnershipError(LookupError):
    """A conversation context exists but belongs to another user.

    The API answers 404 for it, exactly like an unknown context, so a caller
    cannot learn whether somebody else's context id exists.
    """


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

    def bind_owner(self, context_id: str, owner_id: str) -> None:
        """Claim a new context for ``owner_id`` or verify an existing owner."""

    def owned_by(self, context_id: str, owner_id: str) -> bool:
        """Return whether a stored context belongs to ``owner_id``."""

    def purge_expired(self) -> int:
        """Delete conversations older than the retention; return the count."""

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

    def bind_owner(self, context_id: str, owner_id: str) -> None:
        """Accept every owner because nothing is stored."""

    def owned_by(self, context_id: str, owner_id: str) -> bool:
        """Report every context as owned because nothing is stored."""

        return True

    def purge_expired(self) -> int:
        """Delete nothing because nothing is stored."""

        return 0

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
        self.retention_days = settings.retention_days
        self._last_purge = 0.0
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
        self._purge_if_due()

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

    def bind_owner(self, context_id: str, owner_id: str) -> None:
        """Claim a new context for a user, or verify the owner of an existing one.

        A context id that is not stored yet is inserted with an empty history
        and ``OWNER_ID = owner_id``, so later turns (``save`` only updates the
        messages) stay bound to that user. A stored context with another owner,
        or one written before owners were recorded (``OWNER_ID`` is NULL),
        is refused.

        Args:
            context_id: Conversation UUID string.
            owner_id: Validated user id of the caller.

        Raises:
            ContextOwnershipError: The context belongs to someone else.
        """

        self.ensure()
        with self._connection_factory() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f'SELECT "OWNER_ID" FROM {self.quoted_table} '
                    'WHERE "CONTEXT_ID" = ?',
                    (context_id,),
                )
                row = cursor.fetchone()
                if row is not None:
                    if row[0] != owner_id:
                        raise ContextOwnershipError(context_id)
                    return
                cursor.execute(
                    f'INSERT INTO {self.quoted_table} '
                    '("CONTEXT_ID", "MESSAGES", "OWNER_ID", "UPDATED_AT") '
                    "VALUES (?, '[]', ?, CURRENT_UTCTIMESTAMP)",
                    (context_id, owner_id),
                )
                connection.commit()
            except ContextOwnershipError:
                raise
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()

    def owned_by(self, context_id: str, owner_id: str) -> bool:
        """Return whether a stored context belongs to ``owner_id``.

        Args:
            context_id: Conversation UUID string.
            owner_id: Validated user id of the caller.

        Returns:
            True when the context is stored with this owner, False when it is
            absent or owned by somebody else.
        """

        self.ensure()
        with self._connection_factory() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f'SELECT "OWNER_ID" FROM {self.quoted_table} '
                    'WHERE "CONTEXT_ID" = ?',
                    (context_id,),
                )
                row = cursor.fetchone()
            finally:
                cursor.close()
        return row is not None and row[0] == owner_id

    def purge_expired(self) -> int:
        """Delete conversations not updated within ``retention_days``.

        Called on API start and, at most once per ``PURGE_INTERVAL_SECONDS``,
        after a save, so stored conversations (which may contain product data
        and user questions) do not stay in HANA indefinitely (finding #23).

        Returns:
            Number of deleted conversations.
        """

        self.ensure()
        self._last_purge = time.monotonic()
        with self._connection_factory() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f'DELETE FROM {self.quoted_table} '
                    'WHERE "UPDATED_AT" < ADD_DAYS(CURRENT_UTCTIMESTAMP, ?)',
                    (-self.retention_days,),
                )
                deleted = max(cursor.rowcount or 0, 0)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
        if deleted:
            logger.info("Deleted %d conversation(s) older than %d days", deleted, self.retention_days)
        return deleted

    def _purge_if_due(self) -> None:
        """Run :meth:`purge_expired` when the last purge is an interval ago."""

        if time.monotonic() - self._last_purge < PURGE_INTERVAL_SECONDS:
            return
        try:
            self.purge_expired()
        except Exception:
            # Retention must never fail a conversation turn.
            logger.exception("Conversation retention purge failed")

    def close(self) -> None:
        """Release no resources because every operation is short-lived."""
