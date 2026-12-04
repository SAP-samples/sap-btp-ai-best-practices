"""HANA persistence and aggregation for LLM token-usage events.

``UsageRepository`` owns the ``DPP_KG_LLM_USAGE`` table. It has three jobs:

* **record_llm_usage** — persist one usage event emitted by
  ``emit_llm_usage_event``. This is wired as the usage sink at startup so every
  model call is stored in HANA in addition to being printed for Cloud Logging.
* **set_usage_subject / clear_usage** — update one event's resolved product or
  reset the HANA-backed dashboard history.
* **aggregate_usage / usage_by / usage_by_product / usage_timeseries** — read-only rollups that
  back the token-usage dashboard (totals, group-by operation, group-by product,
  and a daily time series).

It extends :class:`ImportRepository` only to reuse ``connection()``; it shares no
state with the import pipeline. The token columns mirror the stable
``btp.llm_usage.v1`` stdout schema so the two never drift.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.kg.hana_imports import ImportRepository
from app.kg.hana_schema import _utc_naive

# Numeric token columns summed by the aggregate reads, in a single place.
_TOKEN_COLUMNS = (
    "INPUT_TOKENS",
    "CACHE_READ_INPUT_TOKENS",
    "CACHE_WRITE_INPUT_TOKENS",
    "INPUT_TOTAL_TOKENS",
    "OUTPUT_TOKENS",
    "REASONING_OUTPUT_TOKENS",
    "TOTAL_TOKENS",
)

# The dashboard exposes these provider-reporting categories separately.  They
# intentionally exclude reasoning output because it is already part of output.
_DASHBOARD_TOKEN_COLUMNS = (
    "INPUT_TOKENS",
    "CACHE_READ_INPUT_TOKENS",
    "CACHE_WRITE_INPUT_TOKENS",
    "INPUT_TOTAL_TOKENS",
    "OUTPUT_TOKENS",
    "TOTAL_TOKENS",
)


def _parse_event_time(value: Any) -> datetime | None:
    """Parse an ISO-8601 event_time string into a naive UTC timestamp.

    Args:
        value: Event ``event_time`` value (ISO-8601 string or datetime).

    Returns:
        Naive UTC datetime, or ``None`` when unparseable.
    """

    if isinstance(value, datetime):
        return _utc_naive(value)
    if not value:
        return None
    try:
        return _utc_naive(datetime.fromisoformat(str(value).replace("Z", "+00:00")))
    except ValueError:
        return None


class UsageRepository(ImportRepository):
    """Persist and aggregate LLM token-usage events."""

    def record_llm_usage(self, event: dict[str, Any]) -> None:
        """Insert one LLM usage event.

        Best-effort by contract of its caller (the usage sink swallows errors),
        but this method itself performs a normal parameterized insert.

        Args:
            event: The mapping produced by ``emit_llm_usage_event``.
        """

        event_time = _parse_event_time(event.get("event_time"))
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    INSERT INTO "DPP_KG_LLM_USAGE" (
                      "EVENT_ID", "EVENT_TIME", "ROUTE", "METHOD", "OPERATION",
                      "MODEL", "PROVIDER", "LLM_ENDPOINT", "SUBJECT_TYPE",
                      "SUBJECT_ID", "CORRELATION_ID", "USER_HASH", "ACTOR_TYPE",
                      "TURN_INDEX", "INPUT_TOKENS", "CACHE_READ_INPUT_TOKENS",
                      "CACHE_WRITE_INPUT_TOKENS", "INPUT_TOTAL_TOKENS",
                      "OUTPUT_TOKENS", "REASONING_OUTPUT_TOKENS", "TOTAL_TOKENS",
                      "LATENCY_MS", "OUTCOME"
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                              ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        _clip(
                            event.get("event_id") or event.get("correlation_id"),
                            36,
                        ),
                        event_time,
                        _clip(event.get("route"), 200),
                        _clip(event.get("method"), 20),
                        _clip(event.get("operation"), 80),
                        _clip(event.get("model"), 120),
                        _clip(event.get("provider"), 60),
                        _clip(event.get("llm_endpoint"), 60),
                        _clip(event.get("subject_type"), 20),
                        _clip(event.get("subject_id"), 40),
                        _clip(event.get("correlation_id"), 64),
                        _clip(event.get("user_hash"), 64),
                        _clip(event.get("actor_type"), 20),
                        _int_or_none(event.get("turn_index")),
                        _int(event.get("input_tokens")),
                        _int(event.get("cache_read_input_tokens")),
                        _int(event.get("cache_write_input_tokens")),
                        _int(event.get("input_total_tokens")),
                        _int(event.get("output_tokens")),
                        _int(event.get("reasoning_output_tokens")),
                        _int(event.get("total_tokens")),
                        _int_or_none(event.get("latency_ms")),
                        _clip(event.get("outcome"), 20),
                    ),
                )
                connection.commit()
            finally:
                cursor.close()

    def set_usage_subject(
        self,
        correlation_id: str,
        *,
        subject_type: str | None,
        subject_id: str | None,
    ) -> None:
        """Set or clear the product subject for one persisted usage event.

        Args:
            correlation_id: Shared request or quality-job correlation identifier.
            subject_type: Dashboard subject grain (``model`` or ``variant``).
            subject_id: Product model or variant identifier.
        """

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    """
                    UPDATE "DPP_KG_LLM_USAGE"
                    SET "SUBJECT_TYPE" = ?, "SUBJECT_ID" = ?
                    WHERE "CORRELATION_ID" = ?
                    """,
                    (
                        _clip(subject_type, 20),
                        _clip(subject_id, 40),
                        _clip(correlation_id, 64),
                    ),
                )
                connection.commit()
            finally:
                cursor.close()

    def clear_usage(self) -> None:
        """Delete every persisted usage event used by the dashboard."""

        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute('DELETE FROM "DPP_KG_LLM_USAGE"')
                connection.commit()
            finally:
                cursor.close()

    def aggregate_usage(
        self,
        *,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        subject_id: str | None = None,
        operation: str | None = None,
    ) -> dict[str, Any]:
        """Return summed token totals and call/latency stats over a filter.

        Args:
            date_from: Optional inclusive lower bound on ``EVENT_TIME``.
            date_to: Optional inclusive upper bound on ``EVENT_TIME``.
            subject_id: Optional exact product-subject filter.
            operation: Optional exact operation filter.

        Returns:
            One dict with ``event_count``, ``avg_latency_ms``, and each summed
            token column (lower-cased keys).
        """

        where, params = self._filters(date_from, date_to, subject_id, operation)
        sums = ", ".join(f'SUM("{col}")' for col in _TOKEN_COLUMNS)
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    SELECT COUNT(*), AVG("LATENCY_MS"), {sums}
                    FROM "DPP_KG_LLM_USAGE"
                    {where}
                    """,
                    params,
                )
                row = cursor.fetchone() or []
                result: dict[str, Any] = {
                    "event_count": int(row[0] or 0),
                    "avg_latency_ms": (
                        round(float(row[1])) if row[1] is not None else None
                    ),
                }
                for index, col in enumerate(_TOKEN_COLUMNS, start=2):
                    result[col.lower()] = int(row[index] or 0)
                return result
            finally:
                cursor.close()

    def usage_by(
        self,
        group_column: str,
        *,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return token totals grouped by one dimension column.

        Args:
            group_column: ``"OPERATION"``, ``"MODEL"``, or ``"SUBJECT_ID"`` —
                validated against a fixed allow-list.
            date_from: Optional inclusive lower bound on ``EVENT_TIME``.
            date_to: Optional inclusive upper bound on ``EVENT_TIME``.
            limit: Maximum groups returned, ordered by total tokens descending.

        Returns:
            One row per group with all four dashboard token categories.

        Raises:
            ValueError: If ``group_column`` is not allow-listed.
        """

        allowed = {"OPERATION", "MODEL", "SUBJECT_ID", "SUBJECT_TYPE"}
        column = group_column.strip().upper()
        if column not in allowed:
            raise ValueError(f"Unsupported group column {group_column!r}")
        where, params = self._filters(date_from, date_to, None, None)
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    SELECT "{column}", COUNT(*),
                           {self._dashboard_sums()}
                    FROM "DPP_KG_LLM_USAGE"
                    {where}
                    GROUP BY "{column}"
                    ORDER BY SUM("TOTAL_TOKENS") DESC
                    LIMIT ?
                    """,
                    (*params, int(limit)),
                )
                return [
                    self._dashboard_row(row[1:], group=row[0])
                    for row in cursor.fetchall()
                ]
            finally:
                cursor.close()

    def usage_by_product(
        self,
        *,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return detailed usage per selected product and model.

        Products are ranked by their total consumption before their model rows
        are returned, so a low-volume model is never dropped from a top product.

        Args:
            date_from: Optional inclusive lower bound on ``EVENT_TIME``.
            date_to: Optional inclusive upper bound on ``EVENT_TIME``.
            limit: Maximum products returned, ordered by total tokens.

        Returns:
            One row per selected product/model with all dashboard token fields.
        """

        where, params = self._filters(date_from, date_to, None, None)
        product_expression = 'COALESCE("SUBJECT_ID", \'unattributed\')'
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    SELECT {product_expression} AS "GROUP"
                    FROM "DPP_KG_LLM_USAGE"
                    {where}
                    GROUP BY {product_expression}
                    ORDER BY SUM("TOTAL_TOKENS") DESC
                    LIMIT ?
                    """,
                    (*params, int(limit)),
                )
                products = [row[0] for row in cursor.fetchall()]
                if not products:
                    return []

                placeholders = ", ".join("?" for _ in products)
                product_where = (
                    f"{where} {'AND' if where else 'WHERE'} "
                    f"{product_expression} IN ({placeholders})"
                )
                cursor.execute(
                    f"""
                    SELECT {product_expression} AS "GROUP",
                           COALESCE("MODEL", 'unknown') AS "MODEL", COUNT(*),
                           {self._dashboard_sums()}
                    FROM "DPP_KG_LLM_USAGE"
                    {product_where}
                    GROUP BY {product_expression}, COALESCE("MODEL", 'unknown')
                    ORDER BY "GROUP" ASC, "MODEL" ASC
                    """,
                    (*params, *products),
                )
                return [
                    self._dashboard_row(row[2:], group=row[0], model=row[1])
                    for row in cursor.fetchall()
                ]
            finally:
                cursor.close()

    def usage_timeseries(
        self,
        *,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        subject_id: str | None = None,
        operation: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return daily token totals for the trend chart.

        Args:
            date_from: Optional inclusive lower bound on ``EVENT_TIME``.
            date_to: Optional inclusive upper bound on ``EVENT_TIME``.
            subject_id: Optional exact product-subject filter.
            operation: Optional exact operation filter.

        Returns:
            One row per day/model ascending with all dashboard token fields.
        """

        where, params = self._filters(date_from, date_to, subject_id, operation)
        with self.connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute(
                    f"""
                    SELECT TO_VARCHAR("EVENT_TIME", 'YYYY-MM-DD') AS "DAY",
                           COALESCE("MODEL", 'unknown') AS "MODEL", COUNT(*),
                           {self._dashboard_sums()}
                    FROM "DPP_KG_LLM_USAGE"
                    {where}
                    GROUP BY TO_VARCHAR("EVENT_TIME", 'YYYY-MM-DD'),
                             COALESCE("MODEL", 'unknown')
                    ORDER BY "DAY" ASC, "MODEL" ASC
                    """,
                    params,
                )
                return [
                    {
                        "day": row[0],
                        **self._dashboard_row(row[2:], model=row[1]),
                    }
                    for row in cursor.fetchall()
                ]
            finally:
                cursor.close()

    @staticmethod
    def _dashboard_sums() -> str:
        """Return the fixed HANA SUM expressions used by dashboard reads."""

        return ", ".join(f'SUM("{column}")' for column in _DASHBOARD_TOKEN_COLUMNS)

    @staticmethod
    def _dashboard_row(
        row: tuple[Any, ...],
        *,
        group: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Map one dashboard aggregate row into stable API field names.

        Args:
            row: ``COUNT`` followed by the six ``_DASHBOARD_TOKEN_COLUMNS`` sums.
            group: Optional operation or product label.
            model: Optional model label for model-granular reads.

        Returns:
            API-ready aggregation values with zero-safe integer totals.
        """

        result = {
            "event_count": int(row[0] or 0),
            "input_tokens": int(row[1] or 0),
            "cache_read_input_tokens": int(row[2] or 0),
            "cache_write_input_tokens": int(row[3] or 0),
            "input_total_tokens": int(row[4] or 0),
            "output_tokens": int(row[5] or 0),
            "total_tokens": int(row[6] or 0),
        }
        if group is not None:
            result["group"] = group
        if model is not None:
            result["model"] = model
        return result

    def _filters(
        self,
        date_from: datetime | None,
        date_to: datetime | None,
        subject_id: str | None,
        operation: str | None,
    ) -> tuple[str, tuple[Any, ...]]:
        """Build a shared WHERE clause and parameter tuple for the reads.

        Args:
            date_from: Optional inclusive lower bound on ``EVENT_TIME``.
            date_to: Optional inclusive upper bound on ``EVENT_TIME``.
            subject_id: Optional exact product-subject filter.
            operation: Optional exact operation filter.

        Returns:
            ``(where_sql, params)`` where ``where_sql`` is empty or begins with
            ``WHERE``.
        """

        clauses: list[str] = []
        params: list[Any] = []
        if date_from is not None:
            clauses.append('"EVENT_TIME" >= ?')
            params.append(_utc_naive(date_from))
        if date_to is not None:
            clauses.append('"EVENT_TIME" <= ?')
            params.append(_utc_naive(date_to))
        if subject_id:
            clauses.append('"SUBJECT_ID" = ?')
            params.append(subject_id)
        if operation:
            clauses.append('"OPERATION" = ?')
            params.append(operation)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, tuple(params)


def _int(value: Any) -> int:
    """Coerce a token value to a non-negative int, defaulting to 0."""

    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


def _int_or_none(value: Any) -> int | None:
    """Coerce to int or return None when absent/unparseable."""

    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clip(value: Any, length: int) -> str | None:
    """Return a length-clipped string or None for empty values."""

    if value is None:
        return None
    text = str(value)
    return text[:length] if text else None
