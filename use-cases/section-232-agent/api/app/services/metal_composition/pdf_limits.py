"""PDF page-count, page-size and render-size bounds.

Uploaded PDFs are parsed with PyMuPDF and rendered to images before they are
sent to the LLM. Without bounds, a PDF with thousands of pages or a single
huge page (a raster of gigapixels at 300-600 DPI) can exhaust memory and CPU.

* :func:`check_pdf_bytes` - opens a PDF and enforces the page-count and
  page-size limits (used at upload time and before analysis).
* :func:`check_item_pdf_pages` - total page budget of all PDFs of one item.
* :func:`bounded_matrix` - render matrix that targets the requested DPI but
  never produces an image whose largest side exceeds ``max_dimension``.
  Rendering directly at the final size gives the same image as rendering
  large and downscaling afterwards, without the large intermediate raster.

Example:
    >>> matrix = bounded_matrix(page, dpi=300, max_dimension=3072)  # doctest: +SKIP
    >>> pixmap = page.get_pixmap(matrix=matrix)  # doctest: +SKIP
"""

from __future__ import annotations

from typing import Iterable

from .limits import ResourceLimits

POINTS_PER_INCH = 72.0


class PdfLimitError(ValueError):
    """A PDF is unreadable or exceeds a page limit. The message names the limit only."""


def _fitz():
    """Import PyMuPDF lazily (kept optional for environments without PDFs)."""
    import fitz  # PyMuPDF

    return fitz


def check_pdf_bytes(content: bytes, limits: ResourceLimits) -> int:
    """Open a PDF and check its page count and page sizes.

    Args:
        content: PDF bytes.
        limits: Resource limits.

    Returns:
        Number of pages.

    Raises:
        PdfLimitError: Unreadable PDF, no pages, more pages than
            ``max_pdf_pages_per_document`` or a page side larger than
            ``max_pdf_page_points``.
    """
    fitz = _fitz()
    try:
        document = fitz.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise PdfLimitError("the file could not be read as a PDF") from exc
    with document:
        page_count = int(document.page_count)
        if page_count <= 0:
            raise PdfLimitError("the PDF has no pages")
        if page_count > limits.max_pdf_pages_per_document:
            raise PdfLimitError(f"it has more than {limits.max_pdf_pages_per_document} pages")
        for page in document:
            rect = page.rect
            if max(rect.width, rect.height) > limits.max_pdf_page_points:
                raise PdfLimitError(
                    f"page {page.number + 1} is larger than {int(limits.max_pdf_page_points / POINTS_PER_INCH)} inches"
                )
    return page_count


def check_item_pdf_pages(pdf_contents: Iterable[bytes], limits: ResourceLimits) -> int:
    """Check every PDF of one item and their total page count.

    Args:
        pdf_contents: Bytes of each PDF assigned to the item.
        limits: Resource limits.

    Returns:
        Total number of pages.

    Raises:
        PdfLimitError: A single PDF breaks a limit, or the total exceeds
            ``max_diagram_pages_per_item``.
    """
    total = 0
    for content in pdf_contents:
        total += check_pdf_bytes(content, limits)
        if total > limits.max_diagram_pages_per_item:
            raise PdfLimitError(f"the documents of this item have more than {limits.max_diagram_pages_per_item} pages")
    return total


def bounded_scale(width_points: float, height_points: float, *, dpi: float, max_dimension: int) -> float:
    """Return the render scale for a page or clip area.

    Args:
        width_points: Width in PDF points.
        height_points: Height in PDF points.
        dpi: Requested resolution.
        max_dimension: Largest allowed side of the rendered image in pixels.

    Returns:
        ``min(dpi / 72, max_dimension / largest side)``, never above the DPI scale.
    """
    scale = float(dpi) / POINTS_PER_INCH
    largest = max(float(width_points), float(height_points), 1.0)
    return min(scale, float(max_dimension) / largest)


def bounded_matrix(page, *, dpi: float, max_dimension: int, clip=None):
    """Build a PyMuPDF matrix that renders at ``dpi`` but at most ``max_dimension`` pixels.

    Args:
        page: PyMuPDF page.
        dpi: Requested resolution.
        max_dimension: Largest allowed image side in pixels.
        clip: Optional clip rectangle (zoom crops); its size is used instead of the page.

    Returns:
        ``fitz.Matrix`` with equal x/y scale.
    """
    fitz = _fitz()
    rect = clip if clip is not None else page.rect
    scale = bounded_scale(rect.width, rect.height, dpi=dpi, max_dimension=max_dimension)
    return fitz.Matrix(scale, scale)
