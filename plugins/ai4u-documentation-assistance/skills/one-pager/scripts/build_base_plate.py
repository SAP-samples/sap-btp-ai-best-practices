"""Rebuild assets/base_plate.png from the AI4U one-pager PowerPoint deck.

Maintainer tool, only needed when the template deck changes (new logo,
background, panels). It keeps one template slide, deletes every shape on it
so that only the slide master artwork is left (background, SAP and AI4U
logos, laptop, arrows, persona circles, Challenge/Solution/Benefits panels),
converts that slide to PDF with LibreOffice and rasterizes it at 3840x2160
with pdftoppm.

With --compare it also reports the bounding box of the pixels that changed
against an existing plate, so you can confirm that only the expected area
(for example the logo) moved. If the changes touch the laptop screen,
persona circles or text areas, recalibrate scripts/layout.py.

Requirements: python-pptx and Pillow (pip), LibreOffice (``soffice``) and
poppler (``pdftoppm``) on PATH.

Examples:
    # Rebuild from the deck, compare with the current plate, write a new file
    python scripts/build_base_plate.py --deck "New one pagers.pptx" \
        --output /tmp/base_plate.png --compare assets/base_plate.png

    # Use another template slide (1-based) than the first one
    python scripts/build_base_plate.py --deck deck.pptx --slide 2 \
        --output assets/base_plate.png

Exit codes: 0 on success, 1 when a tool is missing or a step fails.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WIDTH, HEIGHT = 3840, 2160


def strip_deck(deck, slide_no, out_pptx):
    """Save a copy of ``deck`` that holds only an empty template slide.

    Args:
        deck: path of the source .pptx.
        slide_no: 1-based number of a slide that uses the one-pager layout.
        out_pptx: path of the stripped .pptx to write.

    Returns:
        The part name of the slide layout that the kept slide uses, for the
        log (e.g. ``/ppt/slideLayouts/slideLayout20.xml``).
    """
    from pptx import Presentation  # imported here so --help works without it

    prs = Presentation(str(deck))
    id_list = prs.slides._sldIdLst
    ids = list(id_list)
    if not 1 <= slide_no <= len(ids):
        raise ValueError(f"--slide must be between 1 and {len(ids)}")
    # Drop every other slide, so LibreOffice converts a single page.
    for i, sid in enumerate(ids, start=1):
        if i != slide_no:
            prs.part.drop_rel(sid.rId)
            id_list.remove(sid)
    slide = prs.slides[0]
    # Remove the slide's own shapes; the master artwork stays.
    for shape in list(slide.shapes):
        shape._element.getparent().remove(shape._element)
    prs.save(str(out_pptx))
    return slide.slide_layout.part.partname


def render_png(pptx, workdir, output):
    """Convert the stripped deck to a 3840x2160 PNG at ``output``."""
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(workdir), str(pptx)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    pdf = workdir / (pptx.stem + ".pdf")
    stem = workdir / "plate"
    subprocess.run(["pdftoppm", "-png", "-scale-to-x", str(WIDTH), "-scale-to-y", str(HEIGHT),
                    "-singlefile", str(pdf), str(stem)], check=True, timeout=600)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(stem.with_suffix(".png"), output)


def compare(new_png, old_png):
    """Print the box (in 4K and 1920-basis pixels) where the plates differ."""
    from PIL import Image, ImageChops

    new = Image.open(new_png).convert("RGB")
    old = Image.open(old_png).convert("RGB").resize(new.size)
    box = ImageChops.difference(new, old).convert("L").point(lambda v: 255 if v > 8 else 0).getbbox()
    if box is None:
        print("compare: no visible difference")
        return
    basis = tuple(round(v * 1920 / new.width) for v in box)
    print(f"compare: changed pixels inside {box} (4K), {basis} (1920 basis, as in layout.py)")


def main():
    """CLI entry point: strip the deck, render the plate, optionally compare."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--deck", required=True, help="AI4U one-pager .pptx")
    ap.add_argument("--slide", type=int, default=1, help="1-based template slide to keep (default 1)")
    ap.add_argument("--output", required=True, help="PNG to write")
    ap.add_argument("--compare", help="existing base plate to diff against")
    args = ap.parse_args()

    missing = [tool for tool in ("soffice", "pdftoppm") if shutil.which(tool) is None]
    if missing:
        print(f"error: missing on PATH: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            stripped = workdir / "plate.pptx"
            layout_part = strip_deck(Path(args.deck), args.slide, stripped)
            print(f"kept slide {args.slide} (layout {layout_part}), shapes removed")
            render_png(stripped, workdir, Path(args.output))
    except (ValueError, subprocess.SubprocessError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"wrote {args.output} ({WIDTH}x{HEIGHT})")
    if args.compare:
        compare(Path(args.output), Path(args.compare))


if __name__ == "__main__":
    main()
