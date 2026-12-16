"""Record of the data loads (``ARCF_DP_LOAD_LOG``): which step ran, how it ended and up to which day the data goes.

The steps of a load commit one after the other, so for some minutes new invoices live next to old orders. The rows
of all the steps are written before the first one starts; the forecast does not run until every step is COMPLETED.

Status of a step:
* PENDING: the load has started and the step has not;
* RUNNING: the step is being loaded (it stays like this when the process is killed);
* COMPLETED: loaded;
* FAILED / NOT_RUN: the load stopped after some rows were written; the tables are a mix;
* REJECTED: the load stopped before any row was written; the tables are the ones of the load before.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence

from sqlalchemy import text

from .database import ensure_tables, get_engine

TABLE = "ARCF_DP_LOAD_LOG"


def _now() -> str:
    """Current UTC time as text, so that the order of the rows is the order of the loads."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


class LoadLog:
    """Rows of one load in ``ARCF_DP_LOAD_LOG``.

    Attributes:
        load_id: identifier of the load.
        wrote: whether the load has written any row of data.
    """

    def __init__(self, company_code: str, steps: Sequence[str]) -> None:
        """Write one PENDING row per step.

        Args:
            company_code: company code.
            steps: steps of the load, in order.
        """
        self.company_code = company_code
        self.steps = list(steps)
        self.load_id = str(uuid.uuid4())
        self.wrote = False
        self._done: Dict[str, bool] = {}
        started = _now()
        with get_engine().begin() as conn:
            ensure_tables(conn)
            for step in self.steps:
                conn.execute(
                    text(
                        f'INSERT INTO "{TABLE}" ("COMPANY_CODE", "LOAD_ID", "STEP", "STATUS", "STARTED_AT") '
                        "VALUES (:co, :id, :step, 'PENDING', :at)"
                    ),
                    {"co": company_code, "id": self.load_id, "step": step, "at": started},
                )

    def _update(self, step: str, status: str, **values: Any) -> None:
        """Change the row of one step."""
        sets = ", ".join(f'"{name.upper()}" = :{name}' for name in values)
        with get_engine().begin() as conn:
            conn.execute(
                text(f'UPDATE "{TABLE}" SET "STATUS" = :status{", " + sets if sets else ""} WHERE "LOAD_ID" = :id AND "STEP" = :step'),
                {"status": status, "id": self.load_id, "step": step, **values},
            )

    def begin(self, step: str) -> None:
        """Mark a step as being loaded."""
        self._update(step, "RUNNING", started_at=_now())

    def complete(self, step: str, rows: int, data_until: Optional[str], controls: Optional[Sequence[Any]] = None) -> None:
        """Mark a step as loaded.

        Args:
            step: step.
            rows: rows written.
            data_until: last day the data covers (``YYYY-MM-DD``).
            controls: control results of the step.
        """
        summary = json.dumps([{"name": c.name, "passed": c.passed, "summary": c.summary, "warnings": c.warnings} for c in controls]) if controls else None
        self._update(step, "COMPLETED", finished_at=_now(), data_until=data_until, rows_written=rows, controls=summary)
        self._done[step] = True

    def fail(self, step: str) -> None:
        """Close the log after an error in a step.

        Args:
            step: step that raised the error.
        """
        for s in self.steps:
            if s in self._done:
                continue
            status = "REJECTED" if not self.wrote else ("FAILED" if s == step else "NOT_RUN")
            self._update(s, status, finished_at=_now())
