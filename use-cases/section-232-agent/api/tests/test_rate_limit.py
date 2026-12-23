"""Tests for per-user rate limits, the job queue cap and resource limit loading.

Run:
    cd api && python -m pytest tests/test_rate_limit.py -v
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import rate_limit
from app.main import app
from app.rate_limit import SlidingWindowLimiter
from app.services.metal_composition import get_metal_composition_service, limits
from app.services.metal_composition.classification_jobs import InMemoryClassificationJobStore
from app.services.metal_composition.limits import load_resource_limits


class FakeClock:
    """Manually advanced monotonic clock."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_sliding_window_allows_up_to_the_limit_then_reports_retry_after() -> None:
    clock = FakeClock()
    limiter = SlidingWindowLimiter(clock=clock)
    windows = ((60.0, 2),)
    assert limiter.hit("llm", "jane", windows) is None
    assert limiter.hit("llm", "jane", windows) is None
    retry_after = limiter.hit("llm", "jane", windows)
    assert retry_after is not None and 1.0 <= retry_after <= 60.0
    # Other users and buckets have their own counters.
    assert limiter.hit("llm", "john", windows) is None
    assert limiter.hit("uploads", "jane", windows) is None
    clock.now += 61
    assert limiter.hit("llm", "jane", windows) is None


def test_refused_calls_are_not_counted() -> None:
    clock = FakeClock()
    limiter = SlidingWindowLimiter(clock=clock)
    windows = ((60.0, 1), (3600.0, 1))
    assert limiter.hit("llm", "jane", windows) is None
    assert limiter.hit("llm", "jane", windows) is not None
    clock.now += 61
    # The hourly window is still full; the refused minute call did not add to it.
    assert limiter.hit("llm", "jane", windows) is not None


def test_llm_route_answers_429_with_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METAL_COMPOSITION_RATE_LIMIT_LLM_PER_MINUTE", "1")
    limits.get_resource_limits.cache_clear()
    rate_limit.LIMITER.reset()

    class FakeService:
        def classify_single_item_job(self, *args, **kwargs):  # pragma: no cover - never reached
            raise AssertionError

        def submit_classify_item_job(self, item_id, **kwargs):
            raise KeyError(item_id)

    app.dependency_overrides[get_metal_composition_service] = lambda: FakeService()
    try:
        client = TestClient(app)
        first = client.post("/api/metal-composition/items/mm:1/classify")
        second = client.post("/api/metal-composition/items/mm:1/classify")
    finally:
        app.dependency_overrides.clear()
    assert first.status_code == 404
    assert second.status_code == 429
    assert int(second.headers["retry-after"]) >= 1


def test_job_queue_cap_answers_429(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.metal_composition.job_service import MetalCompositionJobService, TooManyActiveJobsError

    monkeypatch.setenv("METAL_COMPOSITION_MAX_ACTIVE_JOBS", "1")
    limits.get_resource_limits.cache_clear()
    store = InMemoryClassificationJobStore()
    store.submit_job(job_type="single", items=[_seed()])

    class FakeService:
        classification_job_store = store

    with pytest.raises(TooManyActiveJobsError):
        MetalCompositionJobService(FakeService())._ensure_job_capacity()


def test_limit_overrides_ignore_invalid_values() -> None:
    loaded = load_resource_limits(
        {
            "METAL_COMPOSITION_MAX_UPLOAD_PDF_BYTES": "123",
            "METAL_COMPOSITION_MAX_DOCUMENTS_PER_ITEM": "zero",
            "METAL_COMPOSITION_RATE_LIMIT_LLM_PER_MINUTE": "-5",
        }
    )
    defaults = load_resource_limits({})
    assert loaded.max_upload_pdf_bytes == 123
    assert loaded.max_documents_per_item == defaults.max_documents_per_item
    assert loaded.rate_limit_llm_per_minute == defaults.rate_limit_llm_per_minute


def _seed():
    from app.services.metal_composition.classification_jobs import ClassificationJobItemSeed

    return ClassificationJobItemSeed(item_id="mm:1", dataset_scope="mm", position=0)
