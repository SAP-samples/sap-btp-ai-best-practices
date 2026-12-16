"""Category labels that the forecast layers send to SAP-RPT-1 as data.

One definition per value, imported by every forecasting module:

* ``BUCKET_LABELS`` / ``BUCKET_LATER``: due-date groups of an open invoice at the cut-off
  (column ``BUCKET`` of layer A).
* ``BUCKET_OVERDUE_PREFIX``: every overdue group starts with it and no other group does, so
  ``label.startswith(BUCKET_OVERDUE_PREFIX)`` tests "is overdue".
* ``SMALL_CUSTOMER_LINE``: the line that pools the customers below the size threshold
  (100,000 EUR by default) into one line per currency. It is also their ``CUSTOMER_ID``.

SAP-RPT-1 reads the text of a category, so changing one of these values can change the
predictions slightly and invalidates the stored answers in ``ARCF_RPT_CACHE`` (requests are
keyed by their hash). Change them only together with a check of the forecast.

This module has no imports, so any forecasting module can use it without import cycles.
"""

from __future__ import annotations

from typing import Tuple

BUCKET_OVERDUE_PREFIX = "OVERDUE"

BUCKET_LABELS: Tuple[str, ...] = (
    "OVERDUE_90_PLUS",  # overdue by more than 90 days
    "OVERDUE_31_90",    # overdue by 31 to 90 days
    "OVERDUE_1_30",     # overdue by 1 to 30 days
    "DUE_M0",           # due later in the cut-off month
    "DUE_M1",           # due in the next month
    "DUE_M2",           # due in two months
)

BUCKET_LATER = "DUE_LATER"  # due after that

SMALL_CUSTOMER_LINE = "SMALL_CUSTOMERS"
