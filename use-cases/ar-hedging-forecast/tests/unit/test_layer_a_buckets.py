"""Due-date groups of layer A: exact texts and day limits (the model reads the texts as data).

Run from the repository root:
    PYTHONPATH=api:. .venv/bin/python -m pytest tests/unit/test_layer_a_buckets.py -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.forecasting.layer_a import build_cut_snapshots

CUT = pd.Timestamp("2026-08-24")


@pytest.mark.parametrize(
    ("due", "expected"),
    [
        ("2026-05-25", "OVERDUE_90_PLUS"),  # 91 days overdue
        ("2026-05-26", "OVERDUE_31_90"),    # 90
        ("2026-07-24", "OVERDUE_31_90"),    # 31
        ("2026-07-25", "OVERDUE_1_30"),     # 30
        ("2026-08-23", "OVERDUE_1_30"),     # 1
        ("2026-08-24", "DUE_M0"),           # due on the cut-off day
        ("2026-08-31", "DUE_M0"),
        ("2026-09-01", "DUE_M1"),
        ("2026-10-31", "DUE_M2"),
        ("2026-11-01", "DUE_LATER"),
    ],
)
def test_bucket_text_and_limits(due, expected):
    """One open invoice per due date, at a cut-off on 24 August 2026."""
    roots = pd.DataFrame([dict(ROOT_INVOICE_KEY="I1", KUNNR="C1", WAERS="EUR", WRBTR=10.0, DMBTR=10.0, BUDAT="2026-01-10",
                               CPUDT="2026-01-10", NET_DUE_DATE=due, ZTERM="Z030", IN_WINDOW=True)])
    pop, _ = build_cut_snapshots(roots, pd.DataFrame(), pd.DataFrame(), {pd.Period("2026-08", "M"): CUT})
    assert pop["BUCKET"].tolist() == [expected]
