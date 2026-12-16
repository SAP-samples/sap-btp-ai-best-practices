"""
Tests of the seed's band calibration state and 2026-only cycle selection
(docs/band-calibration-backfill.md).

Verifies that:
1. `_band_state` extracts calibration fields (K_SOURCE, K_FACTOR, N_PAST_EXACT, N_PAST_DONOR)
   from a band row and returns empty state when no band row exists;
2. `seed_from_cache` seeds only sales-plan forecast months (2026-01 onward) plus the month-end
   2026-07 cycle, never the 2025 no-sales-plan cycles;
3. 2026-01 and 2026-02 keep Option A default width (`PRIOR`, 0 donor rows).

Run from the repository root:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_seed_band_state.py -q
"""

from __future__ import annotations

import sys
from collections import namedtuple
from pathlib import Path

from sqlalchemy import text

from app.db.connection import get_engine, reset_engine
from app.db.schema import reset_schema_ready

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = REPO_ROOT / "api" / "sample_data"
if str(REPO_ROOT / "api" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "api" / "scripts"))

from seed_hana import _band_state, seed_from_bundle  # noqa: E402

Band = namedtuple("Band", "K_SOURCE K_FACTOR N_PAST_EXACT N_PAST_DONOR")


def test_band_state_carries_calibration_fields():
    """Calibration state fields are copied cleanly from a band row."""
    assert _band_state(Band("PRIOR", 1.25, 0, 0)) == {
        "k_src": "PRIOR",
        "k_fac": 1.25,
        "n_ex": 0,
        "n_don": 0,
    }
    assert _band_state(Band("EXACT", 0.84055, 4, 0)) == {
        "k_src": "EXACT",
        "k_fac": 0.84055,
        "n_ex": 4,
        "n_don": 0,
    }


def test_band_state_empty_when_no_band_row():
    """Without a band row, all four calibration state fields stay None."""
    assert _band_state(None) == {"k_src": None, "k_fac": None, "n_ex": None, "n_don": None}


def test_seed_loads_only_2026_sales_plan_cycles_and_2026_07(tmp_path, monkeypatch):
    """Seed excludes 2025-10..12, keeps 2026-07 EOM, and stores Option A (no donor) ranges."""
    db_file = tmp_path / "test_seed_2026_only.db"
    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("APP_ENV", "development")
    reset_engine()
    reset_schema_ready()

    try:
        counts = seed_from_bundle(SAMPLE_DATA_DIR, replace=True)
        assert counts["runs"] == 8
        assert counts["submissions"] == 7
        assert counts["forecast_lines"] == 196

        with get_engine().connect() as conn:
            runs = conn.execute(
                text('SELECT "ORIGIN_CYCLE", "VARIANT" FROM "ARCF_FORECAST_RUNS" ORDER BY "ORIGIN_CYCLE"')
            ).fetchall()
            cycles = [r[0] for r in runs]
            assert cycles == [
                "2026-01",
                "2026-02",
                "2026-03",
                "2026-04",
                "2026-05",
                "2026-06",
                "2026-07",
                "2026-08",
            ]
            assert dict(runs)["2026-07"] == "MODEL_F_EOM"
            assert all(not c.startswith("2025-") for c in cycles)

            # Option A: no borrowed 2025 donor rows; 2026-01 and 2026-02 stay on PRIOR default width.
            donor_rows = conn.execute(
                text('SELECT COUNT(*) FROM "ARCF_FORECAST_LINES" WHERE "BAND_N_PAST_DONOR" > 0')
            ).scalar()
            assert donor_rows == 0

            jan_feb_sources = {
                r[0]
                for r in conn.execute(
                    text(
                        'SELECT DISTINCT "BAND_K_SOURCE" FROM "ARCF_FORECAST_LINES" '
                        'WHERE "ORIGIN_CYCLE" IN (\'2026-01\', \'2026-02\')'
                    )
                ).fetchall()
            }
            assert jan_feb_sources == {"PRIOR"}
    finally:
        reset_engine()
        reset_schema_ready()
