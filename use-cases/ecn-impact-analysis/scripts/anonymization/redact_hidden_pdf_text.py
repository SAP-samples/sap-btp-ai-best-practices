"""Remove text that is hidden under white boxes from PDF drawings.

Covering text with a white rectangle hides it on screen, but the words stay in
the PDF text layer: they can still be searched, copied or extracted with
``pdftotext``. This script finds those hidden words and removes them for real.

Two passes per page:

1. White-out boxes: a large white-filled shape painted over earlier drawing
   (a manual white-out) is redacted as a whole. Every path and character
   fully inside it is removed, which also deletes outlined lettering and
   vector logos that a text search would not find.
2. Hidden words: each page is rendered, and a word whose box renders as pure
   white (no ink at all) cannot be seen, so it is removed. This pass removes
   text only; vector line art and images are kept.

The page must look exactly as before; the script checks this pixel by pixel.

The document metadata (XMP packet and info dictionary) is removed as well,
because CAD exports store the drawing title, number and owner there.

Each file is checked after saving: the page must render identically, and no
hidden word may remain. Files are rewritten in place (git history keeps the
previous version).

Examples:
    # Redact the drawing fixtures in place
    python3 scripts/anonymization/redact_hidden_pdf_text.py api/app/ecn/fixtures/drawings/*.pdf

    # Only list the hidden words, change nothing
    python3 scripts/anonymization/redact_hidden_pdf_text.py api/app/ecn/fixtures/drawings/*.pdf --dry-run

Requirements: pip install pymupdf rich
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import fitz  # PyMuPDF
from rich.progress import Progress

# Render resolution used to decide whether a word is visible (points -> pixels).
ZOOM = 2.0
# A pixel channel at or above this value counts as white paper.
WHITE_LEVEL = 250
# Redaction passes per page; each pass grows the box by one more point.
MAX_PASSES = 3
# Smallest white box (in square points) treated as a manual white-out.
MIN_BOX_AREA = 500.0
# Extra margin (points) around a white-out box when removing what it hides.
BOX_MARGIN = 2.0


def is_hidden(pixmap: fitz.Pixmap, rect: fitz.Rect) -> bool:
    """Return True when the area of ``rect`` renders without any ink.

    Args:
        pixmap: RGB rendering of the page at ``ZOOM``.
        rect: Word box in PDF points.

    Returns:
        True when every pixel inside the box is white.
    """
    x0, y0 = max(int(rect.x0 * ZOOM), 0), max(int(rect.y0 * ZOOM), 0)
    x1, y1 = min(int(rect.x1 * ZOOM) + 1, pixmap.width), min(int(rect.y1 * ZOOM) + 1, pixmap.height)
    if x1 <= x0 or y1 <= y0:
        return True
    samples, stride, n = pixmap.samples, pixmap.stride, pixmap.n
    for y in range(y0, y1):
        row = samples[y * stride + x0 * n: y * stride + x1 * n]
        if min(row) < WHITE_LEVEL:
            return False
    return True


def hidden_words(page: fitz.Page) -> list[tuple[fitz.Rect, str]]:
    """List the words of a page that cannot be seen.

    Args:
        page: Page to inspect.

    Returns:
        ``(box, text)`` for every word whose box renders pure white.
    """
    pixmap = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), colorspace=fitz.csRGB, alpha=False)
    words = page.get_text("words")
    return [(fitz.Rect(w[:4]), w[4]) for w in words if w[4].strip() and is_hidden(pixmap, fitz.Rect(w[:4]))]


def covering_boxes(page: fitz.Page) -> list[fitz.Rect]:
    """Find white-filled shapes that were drawn on top of earlier content.

    A manual "white-out" is a white filled rectangle painted after the lines,
    outlined lettering or logo it hides. Those hidden paths stay in the file,
    so the box area is redacted as a whole (see ``redact_file``).

    Args:
        page: Page to inspect.

    Returns:
        Rectangles of white boxes larger than ``MIN_BOX_AREA`` that fully
        contain at least one earlier drawing.
    """
    drawings = page.get_drawings()
    boxes = []
    for shape in drawings:
        fill = shape.get("fill")
        rect = shape["rect"]
        if not fill or min(fill[:3]) < 0.99 or rect.width * rect.height < MIN_BOX_AREA:
            continue
        if any(other["seqno"] < shape["seqno"] and other["rect"] in rect for other in drawings):
            boxes.append(fitz.Rect(rect))
    return boxes


def render_bytes(document: fitz.Document) -> list[bytes]:
    """Render every page and return the raw pixel bytes (used to prove nothing visible changed)."""
    return [page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), colorspace=fitz.csRGB, alpha=False).samples
            for page in document]


def redact_file(path: Path, dry_run: bool) -> tuple[int, list[str]]:
    """Redact the hidden words of one PDF in place.

    Args:
        path: PDF to process.
        dry_run: When True, only report the hidden words.

    Returns:
        ``(number of hidden words, sample of their texts)``.

    Raises:
        SystemExit: When the result renders differently or still holds hidden words.
    """
    document = fitz.open(path)
    before = render_bytes(document)
    found: list[str] = []
    for page in document:
        words = hidden_words(page)
        found += [text for _, text in words]
        boxes = covering_boxes(page)
        found += [f"<white box with hidden drawing at {tuple(round(v) for v in box)}>" for box in boxes]
        if dry_run:
            continue
        if boxes:
            # Remove every path and character fully inside a white-out box
            # (outlined lettering, logos). The box area stays white paper.
            # The margin also catches outlined lettering that pokes a fraction
            # of a point out of the box; the render check below proves that no
            # visible pixel changed.
            for box in boxes:
                page.add_redact_annot(box + (-BOX_MARGIN, -BOX_MARGIN, BOX_MARGIN, BOX_MARGIN), fill=False)
            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE,
                                  graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
            words = hidden_words(page)
        # A character is removed only when its box overlaps the redaction area
        # enough, so a word sitting exactly on an edge can survive one pass.
        # Repeat with a slightly larger box (still inside the white area).
        for attempt in range(MAX_PASSES):
            if not words:
                break
            for rect, _ in words:
                page.add_redact_annot(rect + (-attempt, -attempt, attempt, attempt))
            # Remove text only: keep images and vector line art untouched.
            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE,
                                  graphics=fitz.PDF_REDACT_LINE_ART_NONE)
            words = hidden_words(page)
    if dry_run:
        document.close()
        return len(found), found
    # The XMP packet and the info dictionary are not visible on the page but
    # often carry the CAD system's title, number and owner fields.
    document.del_xml_metadata()
    document.set_metadata({})
    temporary = path.with_suffix(".tmp.pdf")
    document.save(temporary, garbage=4, deflate=True)
    document.close()

    check = fitz.open(temporary)
    after = render_bytes(check)
    left = sum(len(hidden_words(page)) for page in check)
    check.close()
    if after != before or left:
        temporary.unlink()
        raise SystemExit(f"{path}: verification failed (render changed={after != before}, hidden left={left})")
    temporary.replace(path)
    return len(found), found


def main() -> int:
    """Parse arguments and redact each PDF with a progress bar."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDF files to redact in place")
    parser.add_argument("--dry-run", action="store_true", help="List hidden words without changing files")
    args = parser.parse_args()

    with Progress() as progress:
        task = progress.add_task("Redacting hidden PDF text", total=len(args.pdfs))
        for path in args.pdfs:
            count, words = redact_file(path, args.dry_run)
            preview = " ".join(words[:12]) + (" ..." if len(words) > 12 else "")
            progress.console.print(f"{path.name}: {count} hidden words{' (dry run)' if args.dry_run else ' removed'}"
                                   f"{': ' + preview if preview else ''}")
            progress.advance(task)
    return 0


if __name__ == "__main__":
    sys.exit(main())
