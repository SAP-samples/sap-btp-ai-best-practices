"""Tests for PDF bounds, the Section 232 prompt budget and history pruning.

Run:
    cd api && python -m pytest tests/test_resource_limits.py -v
"""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from app.services.metal_composition.limits import ResourceLimits
from app.services.metal_composition.pdf_limits import (
    PdfLimitError,
    bounded_matrix,
    bounded_scale,
    check_item_pdf_pages,
    check_pdf_bytes,
)
from app.services.metal_composition.section_232_sources import (
    PersistedSection232Source,
    retrieve_section_232_snippets,
)


def _pdf(pages: int = 1, *, width: float = 595, height: float = 842) -> bytes:
    """Build a small PDF with the given page count and page size."""
    document = fitz.open()
    try:
        for index in range(pages):
            page = document.new_page(width=width, height=height)
            page.insert_text((72, 72), f"page {index + 1}")
        return document.tobytes()
    finally:
        document.close()


def test_bounded_scale_keeps_dpi_for_normal_pages_and_caps_huge_pages() -> None:
    assert bounded_scale(595, 842, dpi=300, max_dimension=4096) == pytest.approx(300 / 72)
    huge = bounded_scale(14400, 14400, dpi=300, max_dimension=3072)
    assert 14400 * huge == pytest.approx(3072)


def test_bounded_matrix_renders_huge_page_at_most_max_dimension() -> None:
    document = fitz.open(stream=_pdf(width=10000, height=6000), filetype="pdf")
    page = document[0]
    pixmap = page.get_pixmap(matrix=bounded_matrix(page, dpi=300, max_dimension=1024))
    assert max(pixmap.width, pixmap.height) <= 1024
    document.close()


def test_check_pdf_bytes_rejects_corrupt_long_and_oversized_documents() -> None:
    limits = ResourceLimits(max_pdf_pages_per_document=2, max_pdf_page_points=1000)
    assert check_pdf_bytes(_pdf(2), limits) == 2
    with pytest.raises(PdfLimitError, match="could not be read"):
        check_pdf_bytes(b"%PDF-1.4 broken", limits)
    with pytest.raises(PdfLimitError, match="more than 2 pages"):
        check_pdf_bytes(_pdf(3), limits)
    with pytest.raises(PdfLimitError, match="larger than"):
        check_pdf_bytes(_pdf(width=1200, height=800), limits)


def test_item_page_budget_counts_all_documents() -> None:
    limits = ResourceLimits(max_diagram_pages_per_item=3)
    assert check_item_pdf_pages([_pdf(1), _pdf(2)], limits) == 3
    with pytest.raises(PdfLimitError, match="more than 3 pages"):
        check_item_pdf_pages([_pdf(2), _pdf(2)], limits)


def test_first_snippet_is_truncated_to_the_prompt_budget() -> None:
    source = PersistedSection232Source(
        source_id="s1",
        filename="notice.pdf",
        content_sha256="hash",
        uploaded_at="2026-01-01T00:00:00Z",
        size_bytes=1,
        page_count=1,
        extraction_status="completed",
        full_text="",
        page_texts=[{"page_number": 1, "text": "7308.90.95 steel " + "x" * 5000, "hts_mentions": ["7308.90.95"]}],
        hts_mentions=["7308.90.95"],
        warnings=[],
    )
    snippets = retrieve_section_232_snippets(
        [source],
        hts_codes=["7308.90.95"],
        metal_keywords=["steel"],
        max_sources=5,
        max_pages_per_source=3,
        max_prompt_chars=100,
    )
    assert snippets
    assert sum(len(snippet.text) for snippet in snippets) <= 100


def test_classification_history_is_pruned_to_the_configured_size(monkeypatch: pytest.MonkeyPatch) -> None:
    from test_section_232_ruleset_follow_up import _SQLiteHANAConnection

    from app.models.metal_composition import MetalCompositionResponse
    from app.services.metal_composition import limits
    from app.services.metal_composition.config import MetalCompositionSettings
    from app.services.metal_composition.ui_state import MetalCompositionUIStateStore

    monkeypatch.setenv("METAL_COMPOSITION_CLASSIFICATION_HISTORY_KEEP", "2")
    limits.get_resource_limits.cache_clear()
    connection = _SQLiteHANAConnection()
    settings = MetalCompositionSettings(workbook_path=Path("/tmp/unused.xlsb"), api_env_path=Path("/tmp/api.env"))
    store = MetalCompositionUIStateStore(settings, connection=connection)
    result = MetalCompositionResponse(status="failed", product_code="PC-1", error="synthetic")
    for index in range(4):
        store.save_classification_snapshot(
            "mm:1", dataset_scope="mm", result=result, last_classified_at=f"2026-01-0{index + 1}T00:00:00Z"
        )
    table = settings.ui_state_classification_history_table
    count = connection._connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
    assert count == 2
    latest = store.get_classification_snapshot("mm:1", dataset_scope="mm")
    assert latest.last_classified_at == "2026-01-04T00:00:00Z"
