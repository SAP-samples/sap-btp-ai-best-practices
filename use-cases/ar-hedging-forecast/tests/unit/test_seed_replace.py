"""Tests that ``seed_from_cache(replace=True)`` leaves no orphan rows behind.

The seed recreates runs, submissions and notifications with new ids. Tables that only hold
references to those ids (per-user notification read marks, stored AI guidance cards) must be
cleared too, otherwise they keep rows that point at ids which no longer exist.

Run:
    PYTHONPATH=api .venv/bin/python -m pytest tests/unit/test_seed_replace.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy import text

from app.db.connection import get_engine, reset_engine
from app.db.schema import reset_schema_ready

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = REPO_ROOT / "api" / "sample_data"


@pytest.fixture
def seeded_db(tmp_path, monkeypatch):
    """Seed an isolated SQLite database from ``api/sample_data/``; yield ``seed_from_bundle``."""
    db_file = tmp_path / "test_seed_replace.db"
    monkeypatch.setenv("TEST_DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("APP_ENV", "development")
    reset_engine()
    reset_schema_ready()

    scripts_dir = str(REPO_ROOT / "api" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from seed_hana import seed_from_bundle

    counts = seed_from_bundle(SAMPLE_DATA_DIR, replace=True)
    assert counts["runs"] >= 1

    yield seed_from_bundle

    reset_engine()
    reset_schema_ready()


def _count(conn, table: str, where: str, params: dict) -> int:
    """Return the number of rows in ``table`` that match the ``where`` clause."""
    return conn.execute(text(f'SELECT COUNT(*) FROM "{table}" WHERE {where}'), params).scalar() or 0


def test_replace_clears_read_marks_and_guidance(seeded_db):
    """Rows that reference seeded ids are gone after a second seed with ``replace=True``."""
    seed_from_cache = seeded_db

    with get_engine().begin() as conn:
        run = conn.execute(
            text('SELECT "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE" FROM "ARCF_FORECAST_RUNS"')
        ).first()
        assert run is not None
        run_id, cycle, company_code = run

        # A notification and one user's read mark on it.
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_NOTIFICATIONS" (
                    "NOTIFICATION_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "TARGET_ROLE", "KIND",
                    "TITLE", "MESSAGE", "SENDER_USER", "SENDER_ROLE", "IS_READ"
                ) VALUES (
                    'test-notification', :c, :co, 'business_partner', 'REMINDER',
                    'Test title', 'Test message', 'tester', 'hedge_manager', 0
                )
                """
            ),
            {"c": cycle, "co": company_code},
        )
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_NOTIFICATION_READS" (
                    "READ_ID", "NOTIFICATION_ID", "USER_ID", "USER_NAME"
                ) VALUES ('test-read', 'test-notification', 'user-1', 'Test User')
                """
            )
        )
        # A stored AI guidance card for the seeded run.
        conn.execute(
            text(
                """
                INSERT INTO "ARCF_AI_GUIDANCE" (
                    "GUIDANCE_ID", "RUN_ID", "ORIGIN_CYCLE", "COMPANY_CODE", "CURRENCY",
                    "TARGET_ROLE", "ENTRY_SOURCE", "FOCUS_ALERT_ID", "STATE_FINGERPRINT",
                    "IS_LATEST", "MODEL_NAME", "TRIGGER_SOURCE", "GUIDANCE_JSON",
                    "TOOLS_USED_JSON", "SKILLS_USED_JSON", "CREATED_BY"
                ) VALUES (
                    'test-guidance', :rid, :c, :co, 'EUR',
                    'business_partner', 'test', 'none', 'fingerprint',
                    1, 'test-model', 'test', '{}',
                    '[]', '[]', 'tester'
                )
                """
            ),
            {"rid": run_id, "c": cycle, "co": company_code},
        )

    seed_from_cache(SAMPLE_DATA_DIR, replace=True)

    with get_engine().connect() as conn:
        assert _count(conn, "ARCF_NOTIFICATIONS", '"NOTIFICATION_ID" = :i', {"i": "test-notification"}) == 0
        assert _count(conn, "ARCF_NOTIFICATION_READS", '"READ_ID" = :i', {"i": "test-read"}) == 0
        assert _count(conn, "ARCF_AI_GUIDANCE", '"GUIDANCE_ID" = :i', {"i": "test-guidance"}) == 0
        # The old run id is gone too, so a surviving guidance row would have been an orphan.
        assert _count(conn, "ARCF_FORECAST_RUNS", '"RUN_ID" = :i', {"i": run_id}) == 0
